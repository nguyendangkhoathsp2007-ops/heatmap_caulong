import math
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DWSepConv(nn.Module):
    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_in, kernel_size=3, stride=stride, padding=1, groups=c_in, bias=False),
            nn.BatchNorm2d(c_in),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_in, c_out, kernel_size=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class ResDWBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = DWSepConv(channels, channels, stride=1)
        self.conv2 = DWSepConv(channels, channels, stride=1)

    def forward(self, x):
        return x + self.conv2(self.conv1(x))


class SPPFLite(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        c_mid = c_in // 2
        self.cv1 = nn.Sequential(
            nn.Conv2d(c_in, c_mid, kernel_size=1, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.pool = nn.MaxPool2d(kernel_size=5, stride=1, padding=2)
        self.cv2 = nn.Sequential(
            nn.Conv2d(c_mid * 4, c_out, kernel_size=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        x0 = self.cv1(x)
        x1 = self.pool(x0)
        x2 = self.pool(x1)
        x3 = self.pool(x2)
        return self.cv2(torch.cat([x0, x1, x2, x3], dim=1))


class BadmintonPlayerNet(nn.Module):
    def __init__(self, img_size=320, grid_s=20):
        super().__init__()
        self.img_size = img_size
        self.grid_s = grid_s

        # Stem: 320 -> 160
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
        )
        # Stage 1: 160 -> 80
        self.stage1 = nn.Sequential(
            DWSepConv(24, 48, stride=2),
            ResDWBlock(48),
        )
        # Stage 2: 80 -> 40 (dac trung do phan giai cao cho VDV o xa & duong bien giay)
        self.stage2 = nn.Sequential(
            DWSepConv(48, 96, stride=2),
            ResDWBlock(96),
        )
        # Stage 3: 40 -> 20 + SPPF-lite
        self.stage3 = nn.Sequential(
            DWSepConv(96, 160, stride=2),
            ResDWBlock(160),
            SPPFLite(160, 160),
        )
        # FPN-lite hop nhat nhanh 40x40 xuong 20x20
        self.skip_down = DWSepConv(96, 64, stride=2)
        self.fuse = nn.Sequential(
            DWSepConv(160 + 64, 128, stride=1),
            ResDWBlock(128),
        )
        # Decoupled Head: tach rieng nhanh phan loai (objectness) & nhanh hoi quy hop (box)
        self.obj_branch = nn.Sequential(
            DWSepConv(128, 64, stride=1),
            nn.Conv2d(64, 1, kernel_size=1),
        )
        self.box_branch = nn.Sequential(
            DWSepConv(128, 64, stride=1),
            nn.Conv2d(64, 4, kernel_size=1),
        )
        nn.init.constant_(self.obj_branch[-1].bias, -2.5)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        f_mid = self.stage2(x)
        f_deep = self.stage3(f_mid)
        fused = self.fuse(torch.cat([f_deep, self.skip_down(f_mid)], dim=1))
        obj = self.obj_branch(fused)
        box = self.box_branch(fused)
        return torch.cat([obj, box], dim=1)


def encode_targets(boxes_list, grid_s=20):
    bsz = len(boxes_list)
    target = torch.zeros((bsz, 5, grid_s, grid_s), dtype=torch.float32)
    obj_mask = torch.zeros((bsz, grid_s, grid_s), dtype=torch.bool)

    for b, boxes in enumerate(boxes_list):
        for xc, yc, bw, bh in boxes:
            gx = min(grid_s - 1, max(0, int(xc * grid_s)))
            gy = min(grid_s - 1, max(0, int(yc * grid_s)))
            tx = xc * grid_s - gx
            ty = yc * grid_s - gy
            target[b, 0, gy, gx] = 1.0
            target[b, 1, gy, gx] = float(np.clip(tx, -0.45, 1.45))
            target[b, 2, gy, gx] = float(np.clip(ty, -0.45, 1.45))
            target[b, 3, gy, gx] = float(np.clip(bw, 1e-3, 0.99))
            target[b, 4, gy, gx] = float(np.clip(bh, 1e-3, 0.99))
            obj_mask[b, gy, gx] = True

    return target, obj_mask


def bbox_ciou(pred_xywh, tgt_xywh, eps=1e-7):
    px, py, pw, ph = pred_xywh.unbind(-1)
    gx, gy, gw, gh = tgt_xywh.unbind(-1)

    px1, py1, px2, py2 = px - pw / 2, py - ph / 2, px + pw / 2, py + ph / 2
    gx1, gy1, gx2, gy2 = gx - gw / 2, gy - gh / 2, gx + gw / 2, gy + gh / 2

    inter_w = (torch.min(px2, gx2) - torch.max(px1, gx1)).clamp(min=0)
    inter_h = (torch.min(py2, gy2) - torch.max(py1, gy1)).clamp(min=0)
    inter = inter_w * inter_h

    area_p = (pw * ph).clamp(min=eps)
    area_g = (gw * gh).clamp(min=eps)
    union = (area_p + area_g - inter).clamp(min=eps)
    iou = inter / union

    cw = (torch.max(px2, gx2) - torch.min(px1, gx1)).clamp(min=eps)
    ch = (torch.max(py2, gy2) - torch.min(py1, gy1)).clamp(min=eps)
    c2 = cw ** 2 + ch ** 2 + eps
    rho2 = (px - gx) ** 2 + (py - gy) ** 2

    v = (4.0 / (math.pi ** 2)) * torch.pow(torch.atan(gw / (gh + eps)) - torch.atan(pw / (ph + eps)), 2)
    with torch.no_grad():
        alpha = v / (1.0 - iou + v + eps)
    return iou - (rho2 / c2 + alpha * v)


def compute_loss(pred, target, obj_mask):
    device = pred.device
    _, _, S, _ = pred.shape

    obj_logits = pred[:, 0]
    tgt_obj = target[:, 0]

    prob = torch.sigmoid(obj_logits)
    bce = F.binary_cross_entropy_with_logits(obj_logits, tgt_obj, reduction="none")
    pt = torch.where(obj_mask, prob, 1.0 - prob)
    alpha = torch.where(obj_mask, 4.0, 0.5)
    focal_weight = alpha * ((1.0 - pt).clamp(min=1e-4) ** 1.5)
    loss_obj = (focal_weight * bce).mean() * 4.0

    num_pos = int(obj_mask.sum().item())
    if num_pos > 0:
        gy_idx, gx_idx = torch.meshgrid(
            torch.arange(S, device=device, dtype=torch.float32),
            torch.arange(S, device=device, dtype=torch.float32),
            indexing="ij",
        )
        # Mo rong do lech tam [-0.5, 1.5]
        px = (gx_idx.unsqueeze(0) + (2.0 * torch.sigmoid(pred[:, 1]) - 0.5)) / S
        py = (gy_idx.unsqueeze(0) + (2.0 * torch.sigmoid(pred[:, 2]) - 0.5)) / S
        pw = torch.sigmoid(pred[:, 3])
        ph = torch.sigmoid(pred[:, 4])

        tx_full = (gx_idx.unsqueeze(0) + target[:, 1]) / S
        ty_full = (gy_idx.unsqueeze(0) + target[:, 2]) / S
        tw_full = target[:, 3]
        th_full = target[:, 4]

        pred_boxes = torch.stack([px, py, pw, ph], dim=-1)[obj_mask]
        tgt_boxes = torch.stack([tx_full, ty_full, tw_full, th_full], dim=-1)[obj_mask]

        ciou = bbox_ciou(pred_boxes, tgt_boxes)
        loss_ciou = (1.0 - ciou).mean()
        loss_l1 = F.smooth_l1_loss(pred_boxes, tgt_boxes, beta=0.02)
        loss_box = 2.5 * loss_ciou + 4.0 * loss_l1
    else:
        loss_box = pred.sum() * 0.0

    return loss_obj + loss_box, float(loss_obj.item()), float(loss_box.item())


def nms_boxes(boxes_xyxy, scores, iou_thresh=0.45):
    if len(boxes_xyxy) == 0:
        return []

    x1, y1, x2, y2 = boxes_xyxy[:, 0], boxes_xyxy[:, 1], boxes_xyxy[:, 2], boxes_xyxy[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = np.maximum(1e-6, areas[i] + areas[order[1:]] - inter)
        order = order[1:][inter / union <= iou_thresh]
    return keep


def decode_predictions(pred_tensor, orig_w, orig_h, conf_thresh=0.35, iou_thresh=0.45):
    pred = pred_tensor[0].detach().cpu()
    S = pred.shape[1]

    obj_prob = torch.sigmoid(pred[0]).numpy()
    ys, xs = np.where(obj_prob >= conf_thresh)
    if len(xs) == 0:
        return []

    tx = 2.0 * torch.sigmoid(pred[1]).numpy()[ys, xs] - 0.5
    ty = 2.0 * torch.sigmoid(pred[2]).numpy()[ys, xs] - 0.5
    tw = torch.sigmoid(pred[3]).numpy()[ys, xs]
    th = torch.sigmoid(pred[4]).numpy()[ys, xs]
    scores = obj_prob[ys, xs]

    xc = (xs + tx) / S * orig_w
    yc = (ys + ty) / S * orig_h
    bw = tw * orig_w
    bh = th * orig_h

    x1 = np.clip(xc - bw / 2.0, 0.0, float(orig_w))
    y1 = np.clip(yc - bh / 2.0, 0.0, float(orig_h))
    x2 = np.clip(xc + bw / 2.0, 0.0, float(orig_w))
    y2 = np.clip(yc + bh / 2.0, 0.0, float(orig_h))

    boxes = np.stack([x1, y1, x2, y2], axis=1)
    keep = nms_boxes(boxes, scores, iou_thresh=iou_thresh)
    return [(float(boxes[i, 0]), float(boxes[i, 1]), float(boxes[i, 2]), float(boxes[i, 3]), float(scores[i])) for i in keep]


class CustomPlayerDetector:
    def __init__(self, weights_path, img_size=320, grid_s=20, cpu_threads=10):
        torch.set_num_threads(cpu_threads)
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
        self.img_size = int(ckpt.get("img_size", img_size))
        self.grid_s = int(ckpt.get("grid_s", grid_s))

        self.model = BadmintonPlayerNet(img_size=self.img_size, grid_s=self.grid_s)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

    def predict(self, frame_bgr, conf_thresh=0.35, iou_thresh=0.45):
        orig_h, orig_w = frame_bgr.shape[:2]
        resized = cv2.resize(frame_bgr, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        rgb = resized[:, :, ::-1].copy()
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        with torch.no_grad():
            pred = self.model(tensor)
        return decode_predictions(pred, orig_w, orig_h, conf_thresh=conf_thresh, iou_thresh=iou_thresh)
