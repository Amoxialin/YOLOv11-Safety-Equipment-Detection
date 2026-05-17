import os
import sqlite3
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from PyQt5.QtCore import QThread, Qt, pyqtSignal
from PyQt5.QtGui import QFont, QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

# 设置 Ultralytics 配置文件目录到项目目录下，避免 Windows 用户目录权限问题
os.environ.setdefault(
    "YOLO_CONFIG_DIR", str(Path(__file__).resolve().parent / ".yolo_cfg")
)

from ultralytics import YOLO

# ====================== 全局常量定义 ======================
# 各状态对应的BGR颜色（用于左上角状态横幅和人体框）
STATUS_COLORS = {
    "COMPLIANT": (52, 199, 89),          # 绿色：合规
    "NO_HELMET": (0, 78, 255),          # 橙色：未戴安全帽
    "NO_VEST": (0, 186, 255),           # 蓝色：未穿反光衣
    "NO_HELMET_AND_NO_VEST": (0, 0, 255),  # 红色：两者均未佩戴
    "NO_PERSON": (255, 180, 0),         # 黄色：画面中无人
}

# 各状态对应的英文文本（用于状态横幅显示）
STATUS_TEXT_EN = {
    "COMPLIANT": "COMPLIANT",
    "NO_HELMET": "NO_HELMET",
    "NO_VEST": "NO_VEST",
    "NO_HELMET_AND_NO_VEST": "NO_HELMET_AND_NO_VEST",
    "NO_PERSON": "NO_PERSON",
}

# 各状态对应的中文文本（用于日志记录和标签显示）
STATUS_TEXT_CN = {
    "COMPLIANT": "人员合规",
    "NO_HELMET": "未佩戴安全帽",
    "NO_VEST": "未佩戴反光衣",
    "NO_HELMET_AND_NO_VEST": "未佩戴安全帽与反光衣",
    "NO_PERSON": "画面无人（暂停报警）",
}

# PPE类别名称和颜色（BGR）：类别0=头盔，类别1=反光衣
PPE_CLASS_NAME = {0: "helmet", 1: "vest"}
PPE_CLASS_COLOR = {0: (255, 0, 0), 1: (255, 255, 0)}  # 蓝色, 青色
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

# ====================== 数据结构定义 ======================

@dataclass
class PPEBox:
    """PPE检测结果结构体：类别ID、置信度、边界框 (x1,y1,x2,y2)"""
    cls_id: int
    conf: float
    box: Tuple[int, int, int, int]

@dataclass
class PersonTrack:
    """单个工人的追踪状态，用于跨帧持续判断违规情况"""
    track_id: int                        # 唯一追踪ID
    bbox: Tuple[int, int, int, int]      # 当前帧的人体框
    lost_frames: int = 0                 # 连续丢失帧数（用于删除失效轨迹）
    no_helmet_frames: int = 0            # 连续未检测到头盔的帧数
    no_vest_frames: int = 0              # 连续未检测到反光衣的帧数
    both_missing_frames: int = 0         # 同时缺少两种装备的连续帧数
    last_alarm_time: Dict[str, float] = field(
        default_factory=lambda: {
            "NO_HELMET": 0.0,
            "NO_VEST": 0.0,
            "NO_HELMET_AND_NO_VEST": 0.0,
        }
    )  # 上次报警的时间戳（按状态分别记录，实现各自防抖）


class ZoomVideoLabel(QLabel):
    """支持鼠标滚轮缩放与双击复位的画面标签。"""
    zoom_wheel_signal = pyqtSignal(int, float, float)  # delta, norm_x, norm_y
    zoom_reset_signal = pyqtSignal()

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta == 0:
            event.ignore()
            return
        if hasattr(event, "position"):
            pos = event.position()
            x = float(pos.x())
            y = float(pos.y())
        else:
            pos = event.pos()
            x = float(pos.x())
            y = float(pos.y())
        w = max(1, self.width())
        h = max(1, self.height())
        nx = max(0.0, min(1.0, x / w))
        ny = max(0.0, min(1.0, y / h))
        self.zoom_wheel_signal.emit(delta, nx, ny)
        event.accept()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.zoom_reset_signal.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


# ====================== 核心推理线程 ======================

class YoloThread(QThread):
    """YOLO推理子线程：负责视频流读取、双模型推理、状态研判、报警触发"""
    # 信号：向主界面传送带检测框的图像帧
    change_pixmap_signal = pyqtSignal(np.ndarray)
    # 信号：报警信号 (状态, 置信度, 帧图像, 追踪ID)
    alarm_signal = pyqtSignal(str, float, np.ndarray, int)

    def __init__(
        self,
        ppe_model_path: str,
        person_model_path: str,
        video_path=0,
        ppe_conf=0.25,
        person_conf=0.30,
        class_conf_thresholds=None,
        alarm_interval=5.0,
        global_alarm_gap=1.0,
        miss_frames_for_alarm=6,
        both_missing_frames_for_alarm=10,
        track_iou_threshold=0.25,
        track_max_lost=20,
        debug_sleep_ms=15,
        use_person_detection=True,
        show_ppe_box=True,
        show_person_box=True,
        show_person_label=True,
        show_banner_stats=True,
    ):
        """初始化参数，全部在构造函数中保存为实例变量"""
        super().__init__()
        self.ppe_model = YOLO(ppe_model_path)          # PPE检测模型（头盔+反光衣）
        self.use_person_detection = use_person_detection
        self.person_model = YOLO(person_model_path) if self.use_person_detection else None
        self.video_path = video_path                    # 视频源，0表示使用摄像头
        self.is_camera_source = not isinstance(video_path, str)
        self.image_mode = (
            isinstance(video_path, str)
            and Path(video_path).suffix.lower() in IMAGE_EXTS
        )
        self.ppe_conf = ppe_conf                        # PPE检测全局置信度阈值
        self.person_conf = person_conf                  # 人体检测全局置信度阈值
        # 分别设置头盔和反光衣的独立阈值，头盔略微放宽以减少漏检
        self.class_conf_thresholds = class_conf_thresholds or {0: 0.16, 1: 0.32}
        self.alarm_interval = alarm_interval            # 同一个人的同类型报警最小间隔（秒）
        self.global_alarm_gap = global_alarm_gap        # 全局任意报警最小间隔（秒）
        self.miss_frames_for_alarm = miss_frames_for_alarm          # 头盔/背心缺失连续帧数阈值
        self.both_missing_frames_for_alarm = both_missing_frames_for_alarm  # 两者均缺失的连续帧数阈值
        self.track_iou_threshold = track_iou_threshold  # 追踪匹配的IOU阈值
        self.track_max_lost = track_max_lost            # 轨迹最多允许丢失帧数（超出则删除）
        self.debug_sleep_ms = debug_sleep_ms            # 每帧处理后的休眠时间，控制帧率
        self.show_ppe_box = show_ppe_box                # 是否在画面中绘制PPE检测框
        self.show_person_box = show_person_box          # 是否绘制人体框（答辩演示时通常关闭）
        self.show_person_label = show_person_label      # 是否绘制人体标签
        self.show_banner_stats = show_banner_stats      # 是否在横幅上显示统计信息（人数/违规数）
        # 人体框过滤参数：抑制“手/局部肢体”被误检为完整人员
        self.min_person_area_ratio = 0.003
        self.min_person_height_ratio = 0.08
        self.min_person_width_ratio = 0.03
        self.person_min_aspect_ratio = 0.22
        self.person_max_aspect_ratio = 1.35
        # 边缘截断过滤：抑制画面边缘“半个人/一只手臂”被识别为完整人员
        self.edge_margin_ratio_x = 0.10
        self.edge_margin_ratio_y = 0.03
        self.edge_min_width_ratio = 0.18
        self.edge_min_height_ratio = 0.20

        # 线程控制标志和状态变量
        self.running = True                             # 线程运行标志
        self.last_global_alarm_time = 0.0               # 上次全局报警的时间戳
        self.next_track_id = 1                          # 下一个可用的追踪ID
        self.tracks: Dict[int, PersonTrack] = {}        # 存储所有活跃轨迹的字典
        self.no_person_frames = 0                       # 连续无人帧计数器
        self.cn_font_path = self._resolve_cn_font_path()  # 中文字体路径（Pillow使用）

    # ---------- 几何计算辅助函数 ----------
    @staticmethod
    def _box_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
        """计算两个边界框的交并比 (IoU)"""
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)
        inter_w = max(0, inter_x2 - inter_x1)
        inter_h = max(0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h
        if inter_area == 0:
            return 0.0

        area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
        area_b = max(1, (bx2 - bx1) * (by2 - by1))
        union = area_a + area_b - inter_area
        return inter_area / max(union, 1e-6)

    @staticmethod
    def _clip_box(box: Tuple[int, int, int, int], w: int, h: int) -> Tuple[int, int, int, int]:
        """将边界框裁剪到图像范围内，防止坐标越界"""
        x1, y1, x2, y2 = box
        x1 = int(np.clip(x1, 0, w - 1))
        y1 = int(np.clip(y1, 0, h - 1))
        x2 = int(np.clip(x2, 0, w - 1))
        y2 = int(np.clip(y2, 0, h - 1))
        if x2 <= x1:
            x2 = min(w - 1, x1 + 1)
        if y2 <= y1:
            y2 = min(h - 1, y1 + 1)
        return x1, y1, x2, y2

    @staticmethod
    def _center_of(box: Tuple[int, int, int, int]) -> Tuple[float, float]:
        """返回边界框的中心点坐标 (x, y)"""
        x1, y1, x2, y2 = box
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    @staticmethod
    def _point_in_box(x: float, y: float, box: Tuple[int, int, int, int]) -> bool:
        """判断点 (x,y) 是否在边界框内部"""
        x1, y1, x2, y2 = box
        return x1 <= x <= x2 and y1 <= y <= y2

    @staticmethod
    def _intersection_ratio(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
        """
        计算 box_a 被 box_b 覆盖的面积占 box_a 总面积的比例。
        用于判断一个框是否显著落在另一个框内部。
        """
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)
        inter_w = max(0, inter_x2 - inter_x1)
        inter_h = max(0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h
        area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
        return inter_area / area_a

    # ---------- 中文字体支持 ----------
    @staticmethod
    def _resolve_cn_font_path() -> Optional[str]:
        """
        查找Windows系统中文字体文件（如微软雅黑、黑体、宋体）。
        若无可用中文字体，则返回None，后续会退化为英文显示。
        """
        font_candidates = [
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\simhei.ttf",
            r"C:\Windows\Fonts\simsun.ttc",
        ]
        for fp in font_candidates:
            if os.path.exists(fp):
                return fp
        return None

    @staticmethod
    def _bgr_to_rgb(color_bgr: Tuple[int, int, int]) -> Tuple[int, int, int]:
        """将BGR颜色转换为RGB，用于Pillow绘制"""
        return int(color_bgr[2]), int(color_bgr[1]), int(color_bgr[0])

    def _draw_cn_text(
        self,
        img: np.ndarray,
        text: str,
        origin: Tuple[int, int],
        text_color_bgr: Tuple[int, int, int] = (255, 255, 255),
        bg_color_bgr: Optional[Tuple[int, int, int]] = None,
        font_size: int = 24,
        padding: int = 6,
    ) -> np.ndarray:
        """
        使用Pillow在图像上绘制中文文本，解决OpenCV无法直接绘制中文的问题。
        如果未找到中文字体，则转义非ASCII字符并用OpenCV绘制英文。
        """
        if self.cn_font_path is None:
            # 无中文字体时，将文本中的非ASCII字符删除，使用OpenCV绘制英文
            safe_text = text.encode("ascii", "ignore").decode("ascii")
            cv2.putText(img, safe_text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color_bgr, 2, cv2.LINE_AA)
            return img

        # BGR -> RGB转换，Pillow需要RGB
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        draw = ImageDraw.Draw(pil_img)
        font = ImageFont.truetype(self.cn_font_path, font_size)

        x, y = origin
        bbox = draw.textbbox((x, y), text, font=font)  # 获取文本边界框
        if bg_color_bgr is not None:
            bg_rgb = self._bgr_to_rgb(bg_color_bgr)
            draw.rectangle(
                (
                    bbox[0] - padding,
                    bbox[1] - padding,
                    bbox[2] + padding,
                    bbox[3] + padding,
                ),
                fill=bg_rgb,
            )
        draw.text((x, y), text, font=font, fill=self._bgr_to_rgb(text_color_bgr))
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    # ---------- 检测结果提取 ----------
    def _extract_person_boxes(self, result, frame_shape) -> List[Tuple[Tuple[int, int, int, int], float]]:
        """
        从YOLO检测结果中提取人体边界框。
        只保留类别ID为0（COCO数据集中的“人”）且置信度达标的框。
        同时过滤掉面积过小的噪声框。
        """
        h, w = frame_shape[:2]
        persons: List[Tuple[Tuple[int, int, int, int], float]] = []
        if not self.use_person_detection:
            return persons
        if result.boxes is None or len(result.boxes) == 0:
            return persons

        frame_area = max(1, h * w)
        min_area = max(32 * 32, int(frame_area * self.min_person_area_ratio))
        min_h = max(32, int(h * self.min_person_height_ratio))
        min_w = max(20, int(w * self.min_person_width_ratio))

        for b in result.boxes:
            cls_id = int(b.cls[0])
            conf = float(b.conf[0])
            if cls_id != 0 or conf < self.person_conf:
                continue
            x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
            box = self._clip_box((x1, y1, x2, y2), w, h)
            bw = box[2] - box[0]
            bh = box[3] - box[1]
            if bw * bh < min_area:
                continue
            if bh < min_h or bw < min_w:
                continue
            aspect = bw / max(1, bh)
            if aspect < self.person_min_aspect_ratio or aspect > self.person_max_aspect_ratio:
                continue
            if self._is_edge_truncated_person(box, frame_shape):
                continue
            persons.append((box, conf))
        return persons

    def _is_edge_truncated_person(self, box: Tuple[int, int, int, int], frame_shape) -> bool:
        """
        边缘截断目标过滤：
        当人体框贴近画面边缘且宽度/高度明显不足时，通常是半身或手臂局部，忽略。
        """
        h, w = frame_shape[:2]
        x1, y1, x2, y2 = box
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        margin_x = int(w * self.edge_margin_ratio_x)
        margin_y = int(h * self.edge_margin_ratio_y)
        touch_lr = (x1 <= margin_x) or (x2 >= w - margin_x)
        touch_tb = (y1 <= margin_y) or (y2 >= h - margin_y)
        narrow = bw < w * self.edge_min_width_ratio
        short = bh < h * self.edge_min_height_ratio
        return (touch_lr and narrow) or (touch_tb and short)

    def _extract_ppe_boxes(self, result, frame_shape) -> List[PPEBox]:
        """
        从YOLO检测结果中提取PPE（头盔、反光衣）边界框。
        仅保留类别ID为0或1，且置信度达到各自阈值的框。
        """
        h, w = frame_shape[:2]
        ppe_boxes: List[PPEBox] = []
        if result.boxes is None or len(result.boxes) == 0:
            return ppe_boxes

        for b in result.boxes:
            cls_id = int(b.cls[0])
            conf = float(b.conf[0])
            min_conf = self.class_conf_thresholds.get(cls_id, self.ppe_conf)
            if cls_id not in (0, 1) or conf < min_conf:
                continue
            x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
            box = self._clip_box((x1, y1, x2, y2), w, h)
            ppe_boxes.append(PPEBox(cls_id=cls_id, conf=conf, box=box))
        return ppe_boxes

    # ---------- 人体追踪系统 ----------
    def _update_tracks(self, person_dets: List[Tuple[Tuple[int, int, int, int], float]]):
        """
        更新人体追踪：使用IOU匹配将当前帧检测框与已有轨迹关联。
        未匹配的检测框创建新轨迹，连续丢失超过阈值的轨迹被删除。
        返回当前帧活跃的轨迹列表 [(track_id, bbox, conf), ...]
        """
        existing_ids = list(self.tracks.keys())
        det_indices = list(range(len(person_dets)))
        matches: List[Tuple[float, int, int]] = []  # (IOU, track_id, detection_index)

        # 计算所有已有轨迹与当前检测框的IOU
        for tid in existing_ids:
            tbox = self.tracks[tid].bbox
            for d_idx in det_indices:
                dbox, _ = person_dets[d_idx]
                iou = self._box_iou(tbox, dbox)
                if iou >= self.track_iou_threshold:
                    matches.append((iou, tid, d_idx))

        # 按IOU降序排序，贪心匹配（每个轨迹和检测框最多匹配一次）
        matches.sort(key=lambda x: x[0], reverse=True)
        assigned_tracks = set()
        assigned_dets = set()
        det_to_tid: Dict[int, int] = {}

        for _, tid, d_idx in matches:
            if tid in assigned_tracks or d_idx in assigned_dets:
                continue
            assigned_tracks.add(tid)
            assigned_dets.add(d_idx)
            det_to_tid[d_idx] = tid
            track = self.tracks[tid]
            track.bbox = person_dets[d_idx][0]
            track.lost_frames = 0  # 重置丢失计数器

        # 未匹配的检测框创建新轨迹
        for d_idx in det_indices:
            if d_idx in assigned_dets:
                continue
            new_track = PersonTrack(track_id=self.next_track_id, bbox=person_dets[d_idx][0])
            self.tracks[self.next_track_id] = new_track
            det_to_tid[d_idx] = self.next_track_id
            self.next_track_id += 1

        # 未匹配的已有轨迹增加丢失计数，超过阈值则删除
        stale_tracks = []
        for tid, track in self.tracks.items():
            if tid not in det_to_tid.values():
                track.lost_frames += 1
                if track.lost_frames > self.track_max_lost:
                    stale_tracks.append(tid)
        for tid in stale_tracks:
            self.tracks.pop(tid, None)

        # 构建当前帧活跃轨迹列表
        active = []
        for d_idx, (dbox, dconf) in enumerate(person_dets):
            tid = det_to_tid[d_idx]
            active.append((tid, dbox, dconf))
        return active

    # ---------- 区域定义（PPE与人体空间关联） ----------
    def _head_region(self, person_box: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        """根据人体框估算头部区域（用于匹配安全帽）"""
        px1, py1, px2, py2 = person_box
        pw = px2 - px1
        ph = py2 - py1
        return (
            int(px1 - 0.16 * pw),
            int(py1 - 0.32 * ph),
            int(px2 + 0.16 * pw),
            int(py1 + 0.56 * ph),
        )

    def _torso_region(self, person_box: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        """根据人体框估算躯干区域（用于匹配反光衣）"""
        px1, py1, px2, py2 = person_box
        pw = px2 - px1
        ph = py2 - py1
        return (
            int(px1 - 0.18 * pw),
            int(py1 + 0.14 * ph),
            int(px2 + 0.18 * pw),
            int(py1 + 0.98 * ph),
        )

    # ---------- 核心：PPE与人体匹配 ----------
    def _match_ppe_to_person(
        self, person_box: Tuple[int, int, int, int], ppe_boxes: List[PPEBox]
    ) -> Tuple[bool, bool, float, float]:
        """
        核心逻辑：判断一个人体是否有效佩戴了头盔和反光衣。
        采用两阶段匹配策略：
        1) 强匹配：PPE框的中心点落在对应的头部/躯干区域内。
        2) 兜底匹配：如果中心点偏差较大，但PPE框与人体框有足够重叠比例（>=0.35），
           且PPE框位于人体上半部分（头盔）或中下部分（反光衣），也视为匹配。
        返回：(是否有头盔, 是否有背心, 头盔最高置信度, 背心最高置信度)
        """
        px1, py1, px2, py2 = person_box
        ph = max(1, py2 - py1)
        head_roi = self._head_region(person_box)
        torso_roi = self._torso_region(person_box)

        best_helmet = 0.0
        best_vest = 0.0

        for ppe in ppe_boxes:
            cx, cy = self._center_of(ppe.box)
            in_person_ratio = self._intersection_ratio(ppe.box, person_box)

            if ppe.cls_id == 0:  # 头盔
                # 策略1：中心点在头部区域
                if self._point_in_box(cx, cy, head_roi):
                    best_helmet = max(best_helmet, ppe.conf)
                # 策略2：重叠比例兜底，降低因头部框偏移导致的漏检
                elif in_person_ratio >= 0.20 and cy <= py1 + 0.82 * ph:
                    best_helmet = max(best_helmet, ppe.conf)
            elif ppe.cls_id == 1:  # 反光衣
                # 策略1：中心点在躯干区域
                if self._point_in_box(cx, cy, torso_roi):
                    best_vest = max(best_vest, ppe.conf)
                # 策略2：重叠比例兜底，适配弯腰和侧身姿态
                elif in_person_ratio >= 0.25 and cy >= py1 + 0.15 * ph:
                    best_vest = max(best_vest, ppe.conf)

        has_helmet = best_helmet > 0.0
        has_vest = best_vest > 0.0
        return has_helmet, has_vest, best_helmet, best_vest

    # ---------- 绘制辅助函数 ----------
    def _draw_label(self, img, text: str, box: Tuple[int, int, int, int], color):
        """在边界框上方绘制中文标签（带背景块）"""
        frame_h, frame_w = img.shape[:2]
        x1, y1, _, _ = box
        font_size = int(max(14, min(56, frame_w / 36.0)))
        label_h = int(font_size * 1.8)
        pad = max(4, int(font_size * 0.28))
        label_w = int(max(160, min(frame_w * 0.48, len(text) * font_size * 1.10 + pad * 4)))
        x2 = min(frame_w - 1, x1 + label_w)
        y_top = max(0, y1 - label_h)
        # 绘制背景块
        cv2.rectangle(img, (x1, y_top), (x2, y1), color, -1)
        # 绘制中文文本
        return self._draw_cn_text(
            img,
            text=text,
            origin=(x1 + pad, max(0, y_top + 2)),
            text_color_bgr=(255, 255, 255),
            bg_color_bgr=None,
            font_size=font_size,
        )

    def _draw_ppe_boxes(self, img: np.ndarray, ppe_boxes: List[PPEBox]) -> np.ndarray:
        """
        在图像上绘制PPE检测框和置信度文本。
        用于展示头盔和反光衣的位置，人体框不显示（保持界面简洁）。
        """
        out = img
        frame_h, frame_w = out.shape[:2]
        ppe_font_scale = max(0.45, min(2.20, frame_w / 1100.0))
        ppe_thickness = max(1, min(4, int(frame_w / 900.0)))
        for ppe in ppe_boxes:
            x1, y1, x2, y2 = ppe.box
            color = PPE_CLASS_COLOR.get(ppe.cls_id, (255, 255, 255))
            label = f"{PPE_CLASS_NAME.get(ppe.cls_id, 'ppe')} {ppe.conf:.2f}"
            cv2.rectangle(out, (x1, y1), (x2, y2), color, ppe_thickness + 1)
            cv2.putText(
                out,
                label,
                (x1, max(18, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                ppe_font_scale,
                color,
                ppe_thickness,
                cv2.LINE_AA,
            )
        return out

    def _draw_global_banner(self, img, status: str, person_count: int, violation_count: int):
        """
        在图像左上角绘制全局状态横幅。
        显示当前画面整体状态（合规/违规类型等），字体大小根据画面尺寸自适应。
        """
        color = STATUS_COLORS.get(status, (255, 255, 255))
        text = STATUS_TEXT_EN.get(status, status)
        if self.show_banner_stats:
            detail = f" | person: {person_count} | violation: {violation_count}"
            full = f"{text}{detail}"
        else:
            full = text

        # 自适应字体大小（限制上限，避免摄像头分辨率较低时放大后遮挡过多）
        frame_h, frame_w = img.shape[:2]
        status_font_scale = max(0.42, min(2.00, frame_w / 1250.0))
        status_thickness = max(1, min(3, int(frame_w / 1100.0)))
        status_y = 28 if frame_h < 720 else 34

        cv2.putText(
            img,
            f"Status: {full}",
            (12, status_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            status_font_scale,
            color,
            status_thickness,
            cv2.LINE_AA,
        )
        return img

    # ---------- 报警触发逻辑 ----------
    def _maybe_emit_alarm(self, track: PersonTrack, status: str, evidence_conf: float, frame: np.ndarray):
        """
        判断是否应该发出报警信号。
        采用两级时间间隔约束：
        1) 全局报警间隔（global_alarm_gap）：防止多个目标连续报警造成干扰。
        2) 同目标同状态报警间隔（alarm_interval）：避免同一目标反复报警。
        只有同时满足两个间隔条件，才会触发报警。
        """
        now = time.time()
        if not self.image_mode:
            if now - self.last_global_alarm_time < self.global_alarm_gap:
                return
            if now - track.last_alarm_time.get(status, 0.0) < self.alarm_interval:
                return
        # 更新时间和触发报警
        track.last_alarm_time[status] = now
        self.last_global_alarm_time = now
        self.alarm_signal.emit(status, evidence_conf, frame.copy(), track.track_id)

    # ---------- 主运行循环 ----------
    def run(self):
        """线程入口函数，持续处理视频流直到停止"""
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            return

        # 摄像头模式提升采集分辨率，避免低清放大后文字“显得过大”
        if self.is_camera_source:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        miss_alarm_frames = 1 if self.image_mode else self.miss_frames_for_alarm
        both_miss_alarm_frames = 1 if self.image_mode else self.both_missing_frames_for_alarm

        while self.running:
            ret, frame = cap.read()
            if not ret:
                break

            # 双模型推理：分别检测PPE和人体
            ppe_result = self.ppe_model.predict(frame, conf=self.ppe_conf, verbose=False)[0]
            person_dets: List[Tuple[Tuple[int, int, int, int], float]] = []
            ppe_boxes = self._extract_ppe_boxes(ppe_result, frame.shape)
            if self.use_person_detection and self.person_model is not None:
                person_result = self.person_model.predict(
                    frame, conf=self.person_conf, classes=[0], verbose=False
                )[0]
                person_dets = self._extract_person_boxes(person_result, frame.shape)

            # 更新人体追踪
            active_tracks = self._update_tracks(person_dets)

            # 复制原始帧用于绘制
            annotated = frame.copy()
            if self.show_ppe_box:
                annotated = self._draw_ppe_boxes(annotated, ppe_boxes)

            # 如果画面中没有任何活跃的人体，显示"无人"状态
            if len(active_tracks) == 0:
                self.no_person_frames += 1
                annotated = self._draw_global_banner(
                    annotated, "NO_PERSON", person_count=0, violation_count=0
                )
                self.change_pixmap_signal.emit(annotated)
                if self.image_mode:
                    break
                QThread.msleep(self.debug_sleep_ms)
                continue
            self.no_person_frames = 0

            violation_count = 0
            status_counter = {"NO_HELMET": 0, "NO_VEST": 0, "NO_HELMET_AND_NO_VEST": 0}

            # 对每个活跃的人体进行独立状态评估
            for track_id, person_box, person_conf in active_tracks:
                track = self.tracks[track_id]
                # 匹配PPE
                has_helmet, has_vest, helmet_conf, vest_conf = self._match_ppe_to_person(person_box, ppe_boxes)

                # 更新连续帧计数器（用于防抖和报警判定）
                if has_helmet:
                    track.no_helmet_frames = 0
                else:
                    track.no_helmet_frames += 1

                if has_vest:
                    track.no_vest_frames = 0
                else:
                    track.no_vest_frames += 1

                if not has_helmet and not has_vest:
                    track.both_missing_frames += 1
                else:
                    track.both_missing_frames = 0

                # 确定该个人的最终状态
                if has_helmet and has_vest:
                    status = "COMPLIANT"
                    box_color = STATUS_COLORS[status]
                    label = f"ID{track_id} 合规"
                elif not has_helmet and not has_vest:
                    status = "NO_HELMET_AND_NO_VEST"
                    box_color = STATUS_COLORS[status]
                    label = f"ID{track_id} 头盔+反光衣缺失"
                elif not has_helmet:
                    status = "NO_HELMET"
                    box_color = STATUS_COLORS[status]
                    label = f"ID{track_id} 未戴安全帽"
                else:  # 只有not has_vest的情况
                    status = "NO_VEST"
                    box_color = STATUS_COLORS[status]
                    label = f"ID{track_id} 未穿反光衣"

                # 统计违规人数和状态分布
                if status != "COMPLIANT":
                    violation_count += 1
                    status_counter[status] += 1

                # 绘制人体框（答辩演示时通常关闭）
                if self.show_person_box:
                    cv2.rectangle(
                        annotated,
                        (person_box[0], person_box[1]),
                        (person_box[2], person_box[3]),
                        box_color,
                        2,
                    )
                    if self.show_person_label:
                        annotated = self._draw_label(annotated, label, person_box, box_color)

                # 判断是否触发报警：连续帧数达标 + 时间间隔约束
                if status == "NO_HELMET" and track.no_helmet_frames >= miss_alarm_frames:
                    self._maybe_emit_alarm(track, status, max(vest_conf, person_conf), annotated)
                elif status == "NO_VEST" and track.no_vest_frames >= miss_alarm_frames:
                    self._maybe_emit_alarm(track, status, max(helmet_conf, person_conf), annotated)
                elif (
                    status == "NO_HELMET_AND_NO_VEST"
                    and track.both_missing_frames >= both_miss_alarm_frames
                ):
                    self._maybe_emit_alarm(track, status, person_conf, annotated)

            # 确定全局状态（取违规人数最多的类型）
            if violation_count == 0:
                global_status = "COMPLIANT"
            else:
                global_status = max(status_counter.items(), key=lambda x: x[1])[0]

            # 绘制全局状态横幅
            annotated = self._draw_global_banner(
                annotated,
                global_status,
                person_count=len(active_tracks),
                violation_count=violation_count,
            )
            # 发送画面到主界面
            self.change_pixmap_signal.emit(annotated)
            if self.image_mode:
                break
            QThread.msleep(self.debug_sleep_ms)  # 控制帧率

        cap.release()

    def stop(self):
        """安全停止线程"""
        self.running = False
        self.wait()

# ====================== 主界面应用程序 ======================

class SafetyEquipmentApp(QMainWindow):
    """PyQt5主窗口类，负责界面布局、用户交互、数据库管理"""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("基于YOLOv11的安全装备检测与违规预警系统")
        self.resize(1180, 760)

        # 获取项目根目录
        self.project_root = Path(__file__).resolve().parent
        # 自动查找最新的PPE模型权重（best.pt）
        self.model_path = self.resolve_latest_ppe_model()
        # 人体模型路径（假设为yolo11n.pt，需提前下载）
        self.person_model_path = str(self.project_root / "yolo11n.pt")
        self.video_path = 0  # 默认使用摄像头
        self.use_person_detection = True
        self.yolo_thread: Optional[YoloThread] = None
        self.latest_frame: Optional[np.ndarray] = None
        self.render_rect = (0, 0, 1, 1)  # 当前画面在video_label中的有效绘制区域(x, y, w, h)
        self.zoom_scale = 1.0
        self.zoom_min = 1.0
        self.zoom_max = 6.0
        self.zoom_center_x = 0.5
        self.zoom_center_y = 0.5
        # 默认关闭人体框和统计信息，避免界面拥挤
        self.show_person_box = False
        self.show_person_label = False
        self.show_banner_stats = True

        self.init_ui()  # 初始化界面
        self.init_db()  # 初始化数据库

    def resolve_latest_ppe_model(self) -> str:
        """
        在项目目录下查找最新的 best.pt 文件。
        优先查找：save_models/best.pt -> runs/**/best.pt
        如果没有找到，返回默认路径。
        """
        candidates: List[Path] = []
        # 优先检查指定目录
        direct = self.project_root / "save_models" / "best.pt"
        if direct.exists():
            candidates.append(direct)

        # 递归查找 save_models 和 runs 下的所有 best.pt
        for p in (self.project_root / "save_models").rglob("best.pt"):
            if p.is_file():
                candidates.append(p)
        for p in (self.project_root / "runs").rglob("best.pt"):
            if p.is_file():
                candidates.append(p)

        if not candidates:
            return str(self.project_root / "save_models" / "best.pt")
        # 返回最新修改的文件
        latest = max(candidates, key=lambda p: p.stat().st_mtime)
        return str(latest)

    def init_ui(self):
        """构建主界面UI：左侧显示视频，右侧控制面板和日志"""
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        # ---------- 左侧：视频显示区域 ----------
        left = QVBoxLayout()
        title = QLabel("实时监控画面")
        title.setFont(QFont("Microsoft YaHei", 12, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)

        self.video_label = ZoomVideoLabel("等待启动检测...")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(720, 520)
        self.video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.video_label.setStyleSheet("background:#1f2d3d;color:white;border-radius:8px;")
        self.video_label.zoom_wheel_signal.connect(self.on_video_zoom_wheel)
        self.video_label.zoom_reset_signal.connect(self.reset_video_zoom)

        left.addWidget(title)
        left.addWidget(self.video_label, 1)

        # ---------- 右侧：控制面板与日志 ----------
        right_container = QWidget()
        right_container.setMinimumWidth(380)
        right_container.setMaximumWidth(560)
        right = QVBoxLayout(right_container)
        panel_title = QLabel("系统控制面板")
        panel_title.setAlignment(Qt.AlignCenter)
        panel_title.setFont(QFont("Microsoft YaHei", 12, QFont.Bold))
        right.addWidget(panel_title)

        frame = QFrame()
        frame.setStyleSheet("background:#ecf0f1;border-radius:8px;")
        btn_layout = QVBoxLayout(frame)

        self.btn_model = self.make_btn("加载 PPE 模型", "#3498db")
        self.btn_video = self.make_btn("导入视频/照片", "#9b59b6")
        self.btn_camera = self.make_btn("切换到摄像头", "#16a085")
        self.btn_start = self.make_btn("开始检测", "#2ecc71")
        self.btn_stop = self.make_btn("停止检测", "#e74c3c")
        self.btn_toggle_id = self.make_btn("ID框显示：关闭", "#7f8c8d")

        btn_layout.addWidget(self.btn_model)
        btn_layout.addWidget(self.btn_video)
        btn_layout.addWidget(self.btn_camera)
        btn_layout.addWidget(self.btn_start)
        btn_layout.addWidget(self.btn_stop)
        btn_layout.addWidget(self.btn_toggle_id)
        right.addWidget(frame)

        log_title = QLabel("违规报警日志")
        log_title.setFont(QFont("Microsoft YaHei", 10, QFont.Bold))
        right.addWidget(log_title)

        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.document().setMaximumBlockCount(300)  # 限制日志最大行数，避免内存溢出
        self.append_log("系统初始化完成。")
        self.append_log(f"当前 PPE 模型：{Path(self.model_path).name}")
        right.addWidget(self.log_text, 1)

        main_layout.addLayout(left, 1)
        main_layout.addWidget(right_container, 0)

        # 绑定按钮事件
        self.btn_model.clicked.connect(self.load_model)
        self.btn_video.clicked.connect(self.load_video)
        self.btn_camera.clicked.connect(self.switch_to_camera)
        self.btn_start.clicked.connect(self.start_detection)
        self.btn_stop.clicked.connect(self.stop_detection)
        self.btn_toggle_id.clicked.connect(self.toggle_person_id_boxes)

    def init_db(self):
        """初始化SQLite数据库，创建违规事件表（若不存在）"""
        os.makedirs("violations", exist_ok=True)  # 创建截图保存目录
        self.conn = sqlite3.connect("safety_logs.db", check_same_thread=False)
        self.cur = self.conn.cursor()
        self.cur.execute(
            """
            CREATE TABLE IF NOT EXISTS warning_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_time TEXT NOT NULL,
                status TEXT NOT NULL,
                confidence REAL,
                image_path TEXT
            )
            """
        )
        self.conn.commit()
        self.append_log("SQLite 日志存储已就绪。")

    def append_log(self, text: str, with_time: bool = False):
        """在日志区域添加一条记录，可选附带时间戳"""
        if with_time:
            ts = datetime.now().strftime("%H:%M:%S")
            self.log_text.append(f"[{ts}] {text}")
        else:
            self.log_text.append(text)

    def load_model(self):
        """通过文件对话框手动选择PPE模型权重文件（.pt）"""
        model_file, _ = QFileDialog.getOpenFileName(
            self,
            "选择 PPE 模型权重",
            str(self.project_root),
            "模型文件 (*.pt);;所有文件 (*)",
        )
        if not model_file:
            self.append_log("取消加载模型。")
            return
        self.model_path = model_file
        self.append_log(f"已切换 PPE 模型：{Path(self.model_path).name}")

    def load_video(self):
        """导入本地媒体文件（图片或视频），并显示预览"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择工地测试视频或照片",
            "",
            "媒体文件 (*.mp4 *.avi *.mov *.mkv *.jpg *.jpeg *.png *.bmp);;所有文件 (*)",
        )
        if not file_path:
            self.append_log("取消文件选择，继续使用当前视频源。")
            return

        self.video_path = file_path
        self.reset_video_zoom()
        file_name = os.path.basename(file_path)
        ext = os.path.splitext(file_path)[1].lower()

        # 图片：直接读取并显示
        if ext in {".jpg", ".jpeg", ".png", ".bmp"}:
            img = cv2.imread(file_path)
            if img is not None:
                self.update_image(img)
            self.append_log(f"已导入图片：{file_name}")
            return

        # 视频：读取首帧预览
        if ext in {".mp4", ".avi", ".mov", ".mkv"}:
            cap = cv2.VideoCapture(file_path)
            ret, frame = cap.read()
            cap.release()
            if ret and frame is not None:
                self.update_image(frame)
                self.append_log(f"已导入视频并预览首帧：{file_name}")
            else:
                self.append_log(f"视频读取失败：{file_name}")
            return

        self.append_log(f"暂不支持该文件格式：{file_name}")

    def switch_to_camera(self):
        """
        切换输入源为摄像头0。
        若当前正在检测，会先停止当前线程，切换后自动重启检测。
        """
        prev_source = self.video_path
        was_running = bool(self.yolo_thread and self.yolo_thread.isRunning())

        if was_running:
            self.append_log("检测运行中，正在切换到摄像头0并重启检测...")
            self.yolo_thread.stop()

        self.video_path = 0
        self.reset_video_zoom()

        cap = cv2.VideoCapture(0)
        ret, frame = cap.read()
        cap.release()

        if not ret or frame is None:
            self.append_log("摄像头0读取失败，已保留原输入源。")
            self.video_path = prev_source
            if was_running:
                self.start_detection()
            return

        self.update_image(frame)
        self.append_log("已切换到摄像头0，预览首帧成功。")
        if was_running:
            self.start_detection()

    def start_detection(self):
        """启动检测线程（仅当没有运行中的线程且模型文件存在）"""
        if self.yolo_thread and self.yolo_thread.isRunning():
            self.append_log("检测已在运行中，请勿重复启动。")
            return

        if not os.path.exists(self.model_path):
            self.append_log("PPE 模型不存在，请重新选择。")
            return
        if self.use_person_detection and not os.path.exists(self.person_model_path):
            self.append_log(f"人体模型不存在：{self.person_model_path}")
            return

        self.reset_video_zoom()
        is_image_mode = (
            isinstance(self.video_path, str)
            and Path(self.video_path).suffix.lower() in IMAGE_EXTS
        )
        if is_image_mode:
            self.append_log("启动检测线程：静态图片单帧判定（将直接触发报警与日志写入）。")
        else:
            self.append_log("启动检测线程：人体锚点 + PPE 关联 + 时序报警。")
        self.yolo_thread = YoloThread(
            ppe_model_path=self.model_path,
            person_model_path=self.person_model_path,
            video_path=self.video_path,
            ppe_conf=0.25,
            person_conf=0.38,
            class_conf_thresholds={0: 0.16, 1: 0.32},
            alarm_interval=5.0,
            global_alarm_gap=1.0,
            miss_frames_for_alarm=6,
            both_missing_frames_for_alarm=10,
            track_iou_threshold=0.30,
            track_max_lost=20,
            debug_sleep_ms=15,
            use_person_detection=self.use_person_detection,
            show_ppe_box=True,
            show_person_box=self.show_person_box,
            show_person_label=self.show_person_label,
            show_banner_stats=self.show_banner_stats,
        )
        self.yolo_thread.change_pixmap_signal.connect(self.update_image)
        self.yolo_thread.alarm_signal.connect(self.handle_alarm)
        self.yolo_thread.start()

    def stop_detection(self):
        """停止检测线程"""
        if self.yolo_thread and self.yolo_thread.isRunning():
            self.yolo_thread.stop()
            self.append_log("检测线程已停止。")
        else:
            self.append_log("当前没有运行中的检测线程。")

    def toggle_person_id_boxes(self):
        enabled = not self.show_person_box
        self.show_person_box = enabled
        self.show_person_label = enabled
        state = "开启" if enabled else "关闭"
        self.btn_toggle_id.setText(f"ID框显示：{state}")
        self.append_log(f"人物ID框显示已{state}。")
        if self.yolo_thread and self.yolo_thread.isRunning():
            self.yolo_thread.show_person_box = enabled
            self.yolo_thread.show_person_label = enabled

    @staticmethod
    def _clamp(v: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, v))

    @staticmethod
    def _compute_crop_bounds(
        frame_w: int,
        frame_h: int,
        zoom_scale: float,
        center_x_norm: float,
        center_y_norm: float,
    ) -> Tuple[int, int, int, int]:
        zoom = max(1.0, zoom_scale)
        crop_w = max(2, min(frame_w, int(round(frame_w / zoom))))
        crop_h = max(2, min(frame_h, int(round(frame_h / zoom))))
        cx = SafetyEquipmentApp._clamp(center_x_norm, 0.0, 1.0) * frame_w
        cy = SafetyEquipmentApp._clamp(center_y_norm, 0.0, 1.0) * frame_h
        x1 = int(round(cx - crop_w / 2.0))
        y1 = int(round(cy - crop_h / 2.0))
        x1 = max(0, min(frame_w - crop_w, x1))
        y1 = max(0, min(frame_h - crop_h, y1))
        return x1, y1, x1 + crop_w, y1 + crop_h

    def _get_zoomed_frame(self, frame: np.ndarray) -> np.ndarray:
        if self.zoom_scale <= 1.001:
            return frame
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = self._compute_crop_bounds(
            w, h, self.zoom_scale, self.zoom_center_x, self.zoom_center_y
        )
        return frame[y1:y2, x1:x2]

    def _render_latest_frame(self):
        if self.latest_frame is None:
            return
        target_w = max(1, self.video_label.width())
        target_h = max(1, self.video_label.height())
        zoomed = self._get_zoomed_frame(self.latest_frame)
        fitted, rect = self._resize_keep_aspect_with_padding(zoomed, target_w, target_h)
        self.render_rect = rect
        rgb = cv2.cvtColor(fitted, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        self.video_label.setPixmap(QPixmap.fromImage(qimg))

    def on_video_zoom_wheel(self, delta: int, nx: float, ny: float):
        if self.latest_frame is None:
            return
        h, w = self.latest_frame.shape[:2]
        label_w = max(1, self.video_label.width())
        label_h = max(1, self.video_label.height())
        mx = nx * label_w
        my = ny * label_h
        rx, ry, rw, rh = self.render_rect
        # 将鼠标点从“控件坐标”映射到“图像显示区域坐标”，避免落在留边区时缩放跳变
        img_nx = self._clamp((mx - rx) / max(1, rw), 0.0, 1.0)
        img_ny = self._clamp((my - ry) / max(1, rh), 0.0, 1.0)

        old_zoom = self.zoom_scale
        zoom_step = 1.15
        if delta > 0:
            new_zoom = min(self.zoom_max, old_zoom * zoom_step)
        else:
            new_zoom = max(self.zoom_min, old_zoom / zoom_step)
        if abs(new_zoom - old_zoom) < 1e-6:
            return

        ox1, oy1, ox2, oy2 = self._compute_crop_bounds(
            w, h, old_zoom, self.zoom_center_x, self.zoom_center_y
        )
        old_crop_w = max(1, ox2 - ox1)
        old_crop_h = max(1, oy2 - oy1)
        fx = ox1 + img_nx * old_crop_w
        fy = oy1 + img_ny * old_crop_h

        new_crop_w = max(2, min(w, int(round(w / new_zoom))))
        new_crop_h = max(2, min(h, int(round(h / new_zoom))))
        new_x1 = int(round(fx - img_nx * new_crop_w))
        new_y1 = int(round(fy - img_ny * new_crop_h))
        new_x1 = max(0, min(w - new_crop_w, new_x1))
        new_y1 = max(0, min(h - new_crop_h, new_y1))
        new_cx = (new_x1 + new_crop_w / 2.0) / w
        new_cy = (new_y1 + new_crop_h / 2.0) / h

        self.zoom_scale = new_zoom
        self.zoom_center_x = self._clamp(new_cx, 0.0, 1.0)
        self.zoom_center_y = self._clamp(new_cy, 0.0, 1.0)
        self._render_latest_frame()

    def reset_video_zoom(self):
        self.zoom_scale = 1.0
        self.zoom_center_x = 0.5
        self.zoom_center_y = 0.5
        self._render_latest_frame()

    @staticmethod
    def _resize_keep_aspect_with_padding(
        img: np.ndarray, target_w: int, target_h: int
    ) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """
        保持原图比例并完整显示（不裁剪不拉伸）：
        采用 letterbox 方式居中显示，返回画布和有效图像区域。
        """
        h, w = img.shape[:2]
        if w <= 0 or h <= 0 or target_w <= 0 or target_h <= 0:
            return img, (0, 0, max(1, w), max(1, h))
        scale = min(target_w / float(w), target_h / float(h))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        interp = cv2.INTER_LINEAR if scale >= 1.0 else cv2.INTER_AREA
        resized = cv2.resize(img, (new_w, new_h), interpolation=interp)
        canvas = np.full((target_h, target_w, 3), (31, 45, 61), dtype=np.uint8)
        x1 = max(0, (target_w - new_w) // 2)
        y1 = max(0, (target_h - new_h) // 2)
        canvas[y1 : y1 + new_h, x1 : x1 + new_w] = resized
        return canvas, (x1, y1, new_w, new_h)

    def update_image(self, cv_img):
        """将OpenCV图像转换为QPixmap并显示在界面标签上"""
        self.latest_frame = cv_img.copy()
        self._render_latest_frame()

    def handle_alarm(self, status: str, max_conf: float, frame: np.ndarray, track_id: int):
        """处理报警事件：记录日志、保存截图、写入数据库、播放蜂鸣"""
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        event_name = STATUS_TEXT_CN.get(status, status)
        self.append_log(
            f"⚠️ 报警：目标ID={track_id}，事件={event_name}，证据置信度={max_conf:.2f}",
            with_time=True,
        )

        # 保存违规截图（文件名包含状态、ID和时间戳）
        img_path = (
            f"violations/{status}_ID{track_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        )
        cv2.imwrite(img_path, frame)

        # 写入数据库
        self.cur.execute(
            "INSERT INTO warning_events (event_time, status, confidence, image_path) VALUES (?, ?, ?, ?)",
            (ts, status, float(max_conf), img_path),
        )
        self.conn.commit()

        # 播放蜂鸣声（仅Windows有效）
        try:
            import winsound
            winsound.Beep(1800, 300)
        except Exception:
            pass

    def make_btn(self, text, color):
        """创建统一样式的按钮（背景色、圆角、悬停效果）"""
        btn = QPushButton(text)
        btn.setMinimumHeight(42)
        btn.setFont(QFont("Microsoft YaHei", 10, QFont.Bold))
        btn.setStyleSheet(
            f"""
            QPushButton{{background:{color};color:white;border-radius:5px;}}
            QPushButton:hover{{background:#34495e;}}
            """
        )
        return btn

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._render_latest_frame()

    def closeEvent(self, event):
        """窗口关闭时清理资源：停止线程、关闭数据库连接"""
        if self.yolo_thread and self.yolo_thread.isRunning():
            self.yolo_thread.stop()
        if hasattr(self, "conn"):
            self.conn.close()
        event.accept()


# ====================== 程序入口 ======================
if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = SafetyEquipmentApp()
    w.show()
    sys.exit(app.exec_())
