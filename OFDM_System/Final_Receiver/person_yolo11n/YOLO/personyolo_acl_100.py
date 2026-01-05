import numpy as np
import acl
import time
import cv2
import ctypes
import os

# ==================== 配置修改 ====================
MODEL_PATH = "../person_yolo11n.om"
# 修改这里为你接收机保存的图片路径
IMAGE_PATH = "frame_7.png" 
SAVE_PATH = "./frame_out.png"

# 模型输入尺寸 (YOLO通常是640)
MODEL_INPUT_W = 640
MODEL_INPUT_H = 640

# 原始图片尺寸 (你的是100x100)
ORIG_W = 100
ORIG_H = 100

CONF_THRESH = 0.25 
IOU_THRESH = 0.45 
MODEL_BATCH = 1
ACL_MEM_MALLOC_NORMAL_ONLY = 0
ACL_MEMCPY_HOST_TO_DEVICE = 0
ACL_MEMCPY_DEVICE_TO_HOST = 1
ACL_SUCCESS = 0

def check_ret(msg, ret):
    if ret != ACL_SUCCESS:
        raise RuntimeError(f"{msg} failed ret={ret}")

def preprocess(img_np):
    """
    预处理：Resize (100->640) -> Color -> Norm -> Layout
    """
    # 1. 即使是灰度图，cv2.imread 默认读入也是 BGR 3通道，可以直接 resize
    # 必须 resize 到模型输入尺寸，否则内存拷贝会越界
    img = cv2.resize(img_np, (MODEL_INPUT_W, MODEL_INPUT_H))
    
    # 2. BGR 转 RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # 3. 归一化 (0-255 -> 0.0-1.0)
    img = img.astype(np.float32) / 255.0
    
    # 4. HWC -> CHW (3, 640, 640)
    img = img.transpose(2, 0, 1)
    
    # 5. Add Batch Dim -> (1, 3, 640, 640)
    img = np.expand_dims(img, axis=0)
    
    # 6. 内存连续化
    return np.ascontiguousarray(img)

def create_io_resources(model_desc, input_shape):
    input_size = int(np.prod(input_shape) * np.dtype(np.float32).itemsize)
    input_device, ret = acl.rt.malloc(input_size, ACL_MEM_MALLOC_NORMAL_ONLY); check_ret("acl.rt.malloc input", ret)
    input_buf = acl.create_data_buffer(input_device, input_size)
    input_ds = acl.mdl.create_dataset()
    _, ret = acl.mdl.add_dataset_buffer(input_ds, input_buf); check_ret("acl.mdl.add_dataset_buffer input", ret)

    out_num = acl.mdl.get_num_outputs(model_desc)
    output_ds = acl.mdl.create_dataset()
    out_dev, out_sizes, out_bufs = [], [], []
    for i in range(out_num):
        size_i = acl.mdl.get_output_size_by_index(model_desc, i)
        dev_i, ret = acl.rt.malloc(size_i, ACL_MEM_MALLOC_NORMAL_ONLY); check_ret("acl.rt.malloc output", ret)
        buf_i = acl.create_data_buffer(dev_i, size_i)
        _, ret = acl.mdl.add_dataset_buffer(output_ds, buf_i); check_ret("acl.mdl.add_dataset_buffer output", ret)
        out_dev.append(dev_i); out_sizes.append(size_i); out_bufs.append(buf_i)

    return {
        "input_device": input_device,
        "input_size": input_size,
        "input_buf": input_buf,
        "input_ds": input_ds,
        "out_dev": out_dev,
        "out_sizes": out_sizes,
        "out_bufs": out_bufs,
        "output_ds": output_ds,
    }

def destroy_io_resources(io_res):
    ret = acl.rt.free(io_res["input_device"]); check_ret("acl.rt.free input", ret)
    ret = acl.destroy_data_buffer(io_res["input_buf"]); check_ret("acl.destroy_data_buffer input", ret)
    ret = acl.mdl.destroy_dataset(io_res["input_ds"]); check_ret("acl.mdl.destroy_dataset input", ret)
    for dev, buf in zip(io_res["out_dev"], io_res["out_bufs"]):
        ret = acl.rt.free(dev); check_ret("acl.rt.free output", ret)
        ret = acl.destroy_data_buffer(buf); check_ret("acl.destroy_data_buffer output", ret)
    ret = acl.mdl.destroy_dataset(io_res["output_ds"]); check_ret("acl.mdl.destroy_dataset output", ret)

def run_acl_model(model_id, model_desc, host_x, io_res):
    ret = acl.rt.memcpy(io_res["input_device"], io_res["input_size"],
                        acl.util.bytes_to_ptr(host_x.tobytes()),
                        io_res["input_size"], ACL_MEMCPY_HOST_TO_DEVICE); check_ret("acl.rt.memcpy H2D", ret)

    start = time.time()
    ret = acl.mdl.execute(model_id, io_res["input_ds"], io_res["output_ds"]); check_ret("acl.mdl.execute", ret)
    infer_time = time.time() - start

    out_size = io_res["out_sizes"][0]
    host_out_buf = ctypes.create_string_buffer(out_size)
    host_out_ptr = ctypes.addressof(host_out_buf)
    ret = acl.rt.memcpy(host_out_ptr, out_size, io_res["out_dev"][0],
                        out_size, ACL_MEMCPY_DEVICE_TO_HOST); check_ret("acl.rt.memcpy D2H", ret)
    host_out_bytes = acl.util.ptr_to_bytes(host_out_ptr, out_size)
    elem_cnt = out_size // np.dtype(np.float32).itemsize
    
    if elem_cnt == 5 * 8400:
        host_out = np.frombuffer(host_out_bytes, dtype=np.float32).reshape(1, 5, 8400)
    else:
        host_out = np.frombuffer(host_out_bytes, dtype=np.float32).reshape(1, elem_cnt)
    return host_out, infer_time

def postprocess(pred, conf_thresh=CONF_THRESH, iou_thresh=IOU_THRESH):
    arr = pred[0]
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr.squeeze(0)
    if arr.shape == (5, 8400):
        arr = arr.transpose(1, 0)
    elif arr.shape == (8400, 5):
        pass
    else:
        raise ValueError(f"Unexpected pred shape: {arr.shape}")
    
    conf_mask = arr[:, 4] > conf_thresh
    detections = []
    for i in range(arr.shape[0]):
        if not conf_mask[i]:
            continue
        cx, cy, w, h = arr[i, :4]
        conf = arr[i, 4]
        x1 = int(cx - w / 2)
        y1 = int(cy - h / 2)
        x2 = int(cx + w / 2)
        y2 = int(cy + h / 2)
        detections.append([x1, y1, x2, y2, float(conf), 0])
        
    boxes = [d[:4] for d in detections]
    scores = [d[4] for d in detections]
    indices = cv2.dnn.NMSBoxes(boxes, scores, conf_thresh, iou_thresh)
    if len(indices) == 0:
        return []
    if isinstance(indices, np.ndarray):
        indices = indices.flatten()
    else:
        indices = [i[0] if isinstance(i, (list, tuple, np.ndarray)) else i for i in indices]
    return [detections[i] for i in indices]

def draw_boxes(img, detections):
    # 缩放因子：将 640x640 下的坐标 映射回 100x100
    scale_x = ORIG_W / MODEL_INPUT_W
    scale_y = ORIG_H / MODEL_INPUT_H
    
    for det in detections:
        x1, y1, x2, y2, score, cls_id = det
        
        # 坐标变换：缩放回原始尺寸
        x1 = int(x1 * scale_x)
        y1 = int(y1 * scale_y)
        x2 = int(x2 * scale_x)
        y2 = int(y2 * scale_y)
        
        # 边界保护
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(ORIG_W, x2); y2 = min(ORIG_H, y2)
        
        label = f"person {score:.2f}"
        # 图像太小(100px)，线条画细一点 (thickness=1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 1)
        # 字体也调小一点
        cv2.putText(img, label, (x1, max(y1 - 5, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 0), 1)
    return img

def main(mode="print"): 
    if not os.path.exists(IMAGE_PATH):
        print(f"❌ Image not found: {IMAGE_PATH}")
        return

    # 1. 读取 100x100 的原图
    t0 = time.time()
    img_np = cv2.imread(IMAGE_PATH) 
    if img_np is None:
        print(f"❌ Failed to read image: {IMAGE_PATH}")
        return
        
    print(f"Original Image Shape: {img_np.shape}") # Should be (100, 100, 3)

    # 2. 预处理 (100 -> 640)
    img_input = preprocess(img_np)
    t1 = time.time()

    # ACL初始化
    ret = acl.init(); check_ret("acl.init", ret)
    dev_id = 0
    ret = acl.rt.set_device(dev_id); check_ret("acl.rt.set_device", ret)
    ctx, ret = acl.rt.create_context(dev_id); check_ret("acl.rt.create_context", ret)
    stream, ret = acl.rt.create_stream(); check_ret("acl.rt.create_stream", ret)
    model_id, ret = acl.mdl.load_from_file(MODEL_PATH); check_ret("acl.mdl.load_from_file", ret)
    model_desc = acl.mdl.create_desc()
    ret = acl.mdl.get_desc(model_desc, model_id); check_ret("acl.mdl.get_desc", ret)

    io_res = create_io_resources(model_desc, img_input.shape)

    # 推理
    t2 = time.time()
    out, infer_time = run_acl_model(model_id, model_desc, img_input, io_res)
    t3 = time.time()

    # 后处理 (得到 640 尺度下的框)
    detections = postprocess(out)
    t4 = time.time()

    print(f"Prep: {(t1-t0)*1000:.2f}ms, Infer: {(t3-t2)*1000:.2f}ms, Post: {(t4-t3)*1000:.2f}ms")
    print("Detections (640 scale):", detections)

    if mode == "save" or mode == "show":
        # 在 draw_boxes 内部会将坐标缩放回 100x100 并画在原图上
        img_draw = draw_boxes(img_np.copy(), detections)
        
        if mode == "save":
            cv2.imwrite(SAVE_PATH, img_draw)
            print(f"Result saved to: {SAVE_PATH}")
            
        if mode == "show":
            # 100x100 太小看不清，显示时放大一点
            img_show = cv2.resize(img_draw, (400, 400), interpolation=cv2.INTER_NEAREST)
            cv2.imshow("Detections (4x Zoom)", img_show)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

    # 释放资源
    destroy_io_resources(io_res)
    ret = acl.mdl.unload(model_id); check_ret("acl.mdl.unload", ret)
    ret = acl.mdl.destroy_desc(model_desc); check_ret("acl.mdl.destroy_desc", ret)
    ret = acl.rt.destroy_stream(stream); check_ret("acl.rt.destroy_stream", ret)
    ret = acl.rt.destroy_context(ctx); check_ret("acl.rt.destroy_context", ret)
    ret = acl.rt.reset_device(dev_id); check_ret("acl.rt.reset_device", ret)
    ret = acl.finalize(); check_ret("acl.finalize", ret)

if __name__ == "__main__":
    # main("print")
    main("save")
    # main("show")