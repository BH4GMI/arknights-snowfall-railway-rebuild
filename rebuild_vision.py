"""Read the railway minigame HUD and drive its Windows client."""

import ctypes
import json
import math
import re
import time
from collections import Counter
from ctypes import wintypes
from dataclasses import dataclass, replace

import cv2
import numpy as np
from PIL import Image, ImageGrab, ImageOps

from rebuild_app import asset_path
from rebuild_control_glyphs import CONTROL_GLYPHS


SIZE = (1440, 900)
CONTROL_REGIONS = {
    "move": (840, 620, 1440, 880),
    "collect": (840, 620, 1440, 880),
    "end": (1030, 385, 1440, 720),
    "discard": (725, 470, 1440, 815),
    "close": (525, 0, 930, 100),
}
RESOURCE_NAMES = {"crystal": "结晶", "wood": "木材", "gear": "齿轮", "steel": "钢", "fire": "火"}


class RecognitionError(RuntimeError):
    pass


def content_box(image):
    """Locate the game rectangle inside a screenshot that may be letterboxed.

    The minigame lays its HUD out for a 16:10 canvas. Captures from other
    screens, recorders or ratios pad that canvas with bars; trimming them keeps
    every later coordinate in the same place as a native 16:10 capture.
    """
    width, height = image.size
    aspect = width / max(1, height)
    full = (0, 0, width, height)
    gray = np.asarray(image.convert("L"))
    if aspect > 1.62:
        lines, limit = gray.T, 2 * width // 5
    else:
        lines, limit = gray, 2 * height // 5

    def bar(line):
        return line.max() < 40 and line.std() < 8

    start, end = 0, len(lines) - 1
    while start < limit and bar(lines[start]):
        start += 1
    while len(lines) - 1 - end < limit and end > start and bar(lines[end]):
        end -= 1
    trailing = len(lines) - 1 - end
    if min(start, trailing) < 3 and max(start, trailing) < max(4, len(lines) // 50):
        return full
    if aspect > 1.62:
        box = (start, 0, end + 1, height)
    else:
        box = (0, start, width, end + 1)
    trimmed = (box[2] - box[0]) / max(1, box[3] - box[1])
    if abs(trimmed - 1.6) <= 0.04:
        return box
    # A wider native layout can also be letterboxed. Uniform paired borders
    # may be removed even when the canvas inside is not exactly 16:10.
    paired = min(start, trailing) >= 3 and abs(start - trailing) <= max(8, (start + trailing) // 4)
    return box if paired and 1.25 <= trimmed <= 2.5 else full


class MoveUnavailable(RecognitionError):
    def __init__(self, frame):
        super().__init__("当前不能再次前进")
        self.frame = frame


class GatherUnavailable(RecognitionError):
    def __init__(self, frame):
        super().__init__("当前位置已耗尽")
        self.frame = frame


class MouseInput(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG), ("dy", wintypes.LONG), ("data", wintypes.DWORD),
        ("flags", wintypes.DWORD), ("time", wintypes.DWORD), ("extra", ctypes.c_size_t),
    ]


class Input(ctypes.Structure):
    _fields_ = [("kind", wintypes.DWORD), ("mouse", MouseInput)]


@dataclass(frozen=True)
class Card:
    value: int
    center: tuple[int, int]


@dataclass(frozen=True)
class Node:
    resource: str
    x: int
    y: int
    blocked: bool = False


@dataclass(frozen=True)
class ClickTarget:
    point: tuple[int, int]
    client_size: tuple[int, int]


@dataclass(frozen=True)
class Viewport:
    box: tuple[int, int, int, int]
    client_size: tuple[int, int]

    def pixels(self, image):
        if image.size != self.client_size:
            raise RecognitionError("游戏窗口尺寸已改变，需要重新识别画面")
        return desktop_pixels(image.crop(self.box) if self.box != (0, 0, *image.size) else image)

    def target(self, point):
        x, y = point
        if not (0 <= x < SIZE[0] and 0 <= y < SIZE[1]):
            raise RecognitionError("识别到的目标在游戏画面外")
        left, top, right, bottom = self.box
        client_x = left + min(right - left - 1, round(x * (right - left) / SIZE[0]))
        client_y = top + min(bottom - top - 1, round(y * (bottom - top) / SIZE[1]))
        return ClickTarget((client_x, client_y), self.client_size)


@dataclass
class Frame:
    pixels: np.ndarray
    position: int
    cards: tuple[Card, ...]
    nodes: tuple[Node, ...]
    wide: bool
    viewport: Viewport | None = None

    @property
    def hand(self):
        return tuple(sorted(card.value for card in self.cards))

    @property
    def settled_cards(self):
        if not self.cards:
            return True
        xs, ys = zip(*(card.center for card in self.cards))
        gaps = np.diff(xs)
        return xs[0] <= 145 and max(ys) - min(ys) <= 12 and all(gaps >= 40) and (
            len(gaps) <= 1 or max(gaps) - min(gaps) <= max(20, 0.2 * np.median(gaps))
        )


def same_layout(previous, current):
    return len(previous.nodes) == len(current.nodes) and all(
        a.resource == b.resource and math.hypot(a.x - b.x, a.y - b.y) <= 18
        for a, b in zip(previous.nodes, current.nodes)
    )


def same_map(previous, current):
    return same_layout(previous, current) and all(
        a.blocked == b.blocked for a, b in zip(previous.nodes, current.nodes)
    )


def unpack_glyph(sample):
    ink = np.unpackbits(np.frombuffer(bytes.fromhex(sample), dtype=np.uint8))
    return ink.reshape(32, 16).astype(bool)


class Vision:
    def __init__(self):
        self.controls = {
            name: (np.unpackbits(np.frombuffer(bytes.fromhex(bits), np.uint8), count=w * h)
                   .reshape(h, w).astype(np.uint8), threshold)
            for name, (w, h, threshold, bits) in CONTROL_GLYPHS.items()
        }
        path = asset_path("rebuild_glyphs.json")
        data = json.loads(path.read_text(encoding="utf-8"))
        round_data = data.pop("round")
        self.glyphs = {
            int(value): np.array([[cell == "1" for cell in row] for row in rows])
            for value, rows in data.items()
        }
        self.round_glyphs = {
            int(value): [np.array([[cell == "1" for cell in row] for row in rows]) for rows in samples]
            for value, samples in round_data.items()
        }
        font_glyphs = json.loads(asset_path("rebuild_font_glyphs.json").read_text(encoding="utf-8"))
        for digit, sample in font_glyphs["round"].items():
            self.round_glyphs.setdefault(int(digit), []).append(unpack_glyph(sample))
        # Game HUD samples at two thresholds, including narrow stroke variants.
        round_samples = {
            3: (
                "0fe03838f01ce00ee00ee00ee00ee00ef00ef00e000e000e000e001e001c001800600038001c000e000e000ef00ef00fe00fe00fe00ee00ef00ef01c3c3c1fe0",
                "07e03c38781c700e700e700e700e700f700f700f000f000e000e000e000c001800600038001c000e000e000e700f700ff00ff00ff00ff00e700e781e3e3c0ff0",
            ),
            4: ("003c007c007c007c00bc01bc013c013c033c023c023c043c0c3c0c3c083c103c103c103c303c203c603c403c403cc07cffff003c003c003c003c007c007e003e",),
            5: (
                "ffffe001e000e000e000e000e000e000e000e000e620f818f00ce0060006000700070007000700070007e007f007e007e007600760076006700e380c1c3803c0",
                "ffffe003e000e000e000e000e000e000e000e000e660f818f00cf0060006000700070007000700070007e007f007e007e007e007e0076006700e381c1ff807e0",
                "ffffe007e000e000e000e000e000e000e000e000f760fc18f00cf0060007000700070007000700070007e007f007f007e007e007e0077007700e381e1ffc0ff0",
            ),
            9: (
                "03c00038001c000e000e0006000600070007000f000f000f000f000f000f000f000f000f000f001f003f006f000ff00fe00fe00fe00ee00e700e701c3c7807e0",
                "07e01c38300c700e700e700e700f700f700f700f700ff00ff00ff00ff00ff00f700f700f700f380f1c3f07ef000f700f700f700f700f700e700e381c1ff807f0",
            ),
        }
        for digit, samples in round_samples.items():
            for sample in samples:
                self.round_glyphs[digit].append(unpack_glyph(sample))
        for digit, glyph in self.glyphs.items():
            self.round_glyphs.setdefault(digit, []).append(glyph)
        path = asset_path("rebuild_icons.json")
        icons = json.loads(path.read_text(encoding="utf-8"))
        self.discard_text = np.frombuffer(bytes.fromhex(icons.pop("discard_prompt")),
                                          dtype=np.uint8).reshape(19, 87) > 50
        self.icons = {
            RESOURCE_NAMES[key]: np.frombuffer(bytes.fromhex(raw), dtype=np.uint8).reshape(30, 30)
            for key, raw in icons.items()
        }
        self.hud_glyphs = {
            char: [unpack_glyph(sample) for sample in samples]
            for char, samples in font_glyphs["hud"].items()
        }

    @staticmethod
    def normalize(glyph):
        return cv2.resize(glyph.astype("uint8") * 255, (16, 32),
                          interpolation=cv2.INTER_AREA) > 95

    def hud_digits(self, mask, height, slash=False):
        _, labels, boxes, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"))
        chars = []
        for index in sorted(range(1, len(boxes)), key=lambda i: boxes[i][0]):
            x, y, w, h, area = boxes[index]
            if h < height or area < 13:
                continue
            glyph = self.normalize(labels[y:y+h, x:x+w] == index)
            choices = sorted(
                (min(np.mean(glyph != template) for template in glyphs), char)
                for char, glyphs in self.hud_glyphs.items() if slash or char != "/"
            )
            distance, char = choices[0]
            if distance > 0.29 or choices[1][0] - distance < 0.015:
                raise RecognitionError("任务栏有无法可靠区分的数字")
            chars.append(char)
        return "".join(chars)

    def find_icons(self, pixels, box, size, threshold, limit=16):
        left, top, right, bottom = box
        gray = cv2.cvtColor(pixels[top:bottom, left:right], cv2.COLOR_RGB2GRAY)
        width, height = size
        hits = []
        for resource, template in self.icons.items():
            scores = cv2.matchTemplate(gray, cv2.resize(template, size), cv2.TM_CCOEFF_NORMED)
            for _ in range(limit):
                _, score, _, (x, y) = cv2.minMaxLoc(scores)
                if score < threshold:
                    break
                hits.append((score, Node(resource, left+x+width//2, top+y+height//2)))
                scores[max(0, y-20):y+21, max(0, x-20):x+21] = -1
        nodes = []
        for _, node in sorted(hits, key=lambda hit: hit[0], reverse=True):
            if all(math.dist((node.x, node.y), (other.x, other.y)) > 24 for other in nodes):
                nodes.append(node)
        return nodes

    @staticmethod
    def exhaustion_marks(region):
        r, g, b = region.astype(np.int16).transpose(2, 0, 1)
        red = (r > 95) & (r - g > 32) & (r - b > 28)
        _, labels, boxes, _ = cv2.connectedComponentsWithStats(red.astype("uint8"))
        marks = []
        for index, (x, y, width, height, area) in enumerate(boxes[1:], 1):
            if not (23 <= width <= 53 and 18 <= height <= 50 and area >= 90):
                continue
            yy, xx = np.where(labels[y:y + height, x:x + width] == index)
            if np.corrcoef(xx, yy)[0, 1] >= 0.80:
                marks.append((int(x + width // 2), int(y + height // 2)))
        return red, marks

    def exhausted_nodes(self, region, left, top, size, plain_nodes):
        red, marks = self.exhaustion_marks(region)
        if not marks:
            return []
        gray = cv2.cvtColor(region, cv2.COLOR_RGB2GRAY).astype(np.float32)
        templates = {name: cv2.resize(template, size).astype(np.float32)
                     for name, template in self.icons.items()}
        width, height = size
        box_kernel = np.ones((height, width), np.float32)

        def correlate(image, kernel):
            return cv2.matchTemplate(image, kernel, cv2.TM_CCORR)

        nodes = []
        for cx, cy in marks:
            x0, y0 = max(0, cx - width // 2 - 6), max(0, cy - height // 2 - 6)
            x1 = min(region.shape[1], cx + (width + 1) // 2 + 6)
            y1 = min(region.shape[0], cy + (height + 1) // 2 + 6)
            if x1 - x0 < width or y1 - y0 < height:
                raise RecognitionError("耗尽标记太靠近地图边缘，无法确认资源点")
            valid = (~red[y0:y1, x0:x1]).astype(np.float32)
            ink = gray[y0:y1, x0:x1] * valid
            count = np.maximum(correlate(valid, box_kernel), 1)
            ink_sum = correlate(ink, box_kernel)
            ink_var = correlate(ink**2, box_kernel) - ink_sum**2 / count
            ranked = []
            for resource, kernel in templates.items():
                kernel_sum = correlate(valid, kernel)
                kernel_var = correlate(valid, kernel**2) - kernel_sum**2 / count
                covariance = correlate(ink, kernel) - ink_sum * kernel_sum / count
                scores = covariance / np.sqrt(np.maximum(ink_var * kernel_var, 1))
                scores[count < 0.50 * box_kernel.size] = -1
                _, score, _, (x, y) = cv2.minMaxLoc(scores)
                ranked.append((score, resource, left + x0 + x + width // 2,
                               top + y0 + y + height // 2))
            best, second = sorted(ranked, reverse=True)[:2]
            score, resource, x, y = best
            if score < 0.83 or score - second[0] < 0.035:
                nearby = [node for node in plain_nodes
                          if math.dist((node.x, node.y), (left + cx, top + cy)) <= 10]
                if len(nearby) != 1:
                    raise RecognitionError("识别到耗尽标记，无法确认被遮住的资源图标")
                node = nearby[0]
                resource, x, y = node.resource, node.x, node.y
            nodes.append(Node(resource, x, y, True))
        return nodes

    @staticmethod
    def _order_ring(nodes):
        """Order map nodes clockwise around the ring starting from the rightmost node."""
        nodes = list(nodes)
        cx = sum(node.x for node in nodes) / len(nodes)
        cy = sum(node.y for node in nodes) / len(nodes)
        nodes.sort(key=lambda node: math.atan2(node.y - cy, node.x - cx))
        start = max(range(len(nodes)), key=lambda index: nodes[index].x)
        nodes = nodes[start:] + nodes[:start]

        def length(route):
            return sum(math.dist((a.x, a.y), (b.x, b.y)) for a, b in zip(route, route[1:] + route[:1]))

        # A node can sit inside the angular position of its neighbor.
        while True:
            candidates = (
                nodes[:i] + nodes[i:j + 1][::-1] + nodes[j + 1:]
                for i in range(1, len(nodes) - 1) for j in range(i + 1, len(nodes))
            )
            best = min(candidates, key=length)
            if length(best) >= length(nodes) - 1:
                break
            nodes = best
        area = sum(a.x * b.y - b.x * a.y for a, b in zip(nodes, nodes[1:] + nodes[:1]))
        if area < 0:
            nodes[1:] = reversed(nodes[1:])
        return tuple(nodes)

    def map_nodes(self, pixels, wide):
        left, top, right, bottom = 290, 210, 1090, 555
        size = (31, 36) if wide else (30, 30)
        nodes = self.find_icons(pixels, (left, top, right, bottom), size, 0.86)
        exhausted = self.exhausted_nodes(pixels[top:bottom, left:right], left, top, size, nodes)
        nodes = [node for node in nodes if all(
            math.dist((node.x, node.y), (mark.x, mark.y)) > 24 for mark in exhausted
        )] + exhausted
        if len(nodes) < 3:
            raise RecognitionError("没有读到完整的环形地图")
        return self._order_ring(nodes)

    def read_round(self, frame):
        gray = cv2.cvtColor(frame.pixels, cv2.COLOR_RGB2GRAY)
        end = self.control(frame.pixels, "end")
        if frame.wide:
            x, y = end if end is not None else (1310, 516)
            band = gray[max(0, y-106):y-32]
        else:
            x, y = end if end is not None else (1310, 588)
            band = gray[max(0, y-88):y-27]
        dx = x - 1310

        def pair(left, right, min_height):
            votes = Counter()
            for threshold in (92, 111, 125):
                mask = band[:, left:right] < threshold
                _, labels, boxes, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"))
                components = sorted(
                    (box[0], index, box) for index, box in enumerate(boxes[1:], start=1)
                    if box[2] >= 3 and box[3] >= min_height and box[4] >= 32
                )
                for (_, first, a), (_, second, b) in zip(components, components[1:]):
                    if not (0 <= b[0] - a[0] - a[2] <= 14
                            and abs(a[1] - b[1]) <= 5
                            and abs(a[1] + a[3] - b[1] - b[3]) <= 5):
                        continue
                    digits = []
                    for index, (x, y, w, h, _) in ((first, a), (second, b)):
                        glyph = self.normalize(labels[y:y+h, x:x+w] == index)
                        best, alternative = sorted(
                            (min(np.mean(glyph != sample) for sample in templates), number)
                            for number, templates in self.round_glyphs.items()
                        )[:2]
                        if best[0] > 0.29 or alternative[0] - best[0] < 0.02:
                            break
                        digits.append(best[1])
                    if len(digits) == 2 and digits[0] != 0:
                        votes[10 * digits[0] + digits[1]] += 1
                        break
            best = votes.most_common(1)
            return best[0][0] if best and best[0][1] >= 2 else None

        def digit(left, right):
            distances = {value: 1.0 for value in self.round_glyphs if value}
            votes = Counter()
            for threshold in (92, 111, 125, 140):
                mask = band[:, left:right] < threshold
                _, labels, boxes, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"))
                candidates = [(area, index) for index, (_, _, w, h, area) in enumerate(boxes[1:], 1)
                              if h >= 20 and w >= 3]
                if not candidates:
                    continue
                primary = max(candidates)[1]
                x0, y0, width, height, _ = boxes[primary]
                mask = labels == primary
                # Thin strokes can split a single digit into multiple
                # components against the HUD's textured background.
                for index, (x1, y1, w, h, area) in enumerate(boxes[1:], 1):
                    overlap = min(x0 + width, x1 + w) - max(x0, x1)
                    h_gap = max(x0, x1) - min(x0 + width, x1 + w)
                    v_gap = max(y0, y1) - min(y0 + height, y1 + h)
                    merged_width = max(x0 + width, x1 + w) - min(x0, x1)
                    same_vertical = overlap * 2 >= min(width, w) and v_gap <= 3
                    same_digit_loop = (
                        h_gap <= 10 and v_gap <= 3 and merged_width <= max(24, round(height * 0.65))
                        and y1 >= y0 - 4 and y1 + h <= y0 + height + 4
                    )
                    if index != primary and area >= 10 and h >= 4 and (same_vertical or same_digit_loop):
                        mask |= labels == index
                y, x = np.where(mask)
                if len(x) < 14:
                    continue
                glyph = self.normalize(mask[y.min():y.max()+1, x.min():x.max()+1])
                th_distances = {}
                for value in distances:
                    templates = self.round_glyphs[value]
                    d = min(np.mean(glyph != t) for t in templates)
                    th_distances[value] = d
                    if d < distances[value]:
                        distances[value] = d
                th_rank = sorted(th_distances, key=th_distances.get)
                if th_distances[th_rank[0]] <= 0.28 and th_distances[th_rank[1]] - th_distances[th_rank[0]] >= 0.028:
                    votes[th_rank[0]] += 1
            if votes:
                top_votes = votes.most_common(2)
                if len(top_votes) == 1 or top_votes[0][1] > top_votes[1][1]:
                    return top_votes[0][0]
            ranking = sorted(distances, key=distances.get)
            first, second = ranking[:2]
            margin = 0.020 if distances[first] <= 0.18 else 0.028
            if distances[first] > 0.30 or distances[second] - distances[first] < margin:
                raise RecognitionError("无法可靠读取回合数")
            return first

        current = pair(1248+dx, 1310+dx, 28) or digit(1252+dx, 1310+dx)
        total = pair(1318+dx, 1356+dx, 21) or digit(1316+dx, (1344 if frame.wide else 1340)+dx)
        if current > total:
            raise RecognitionError("识别出的回合数超出范围")
        return current, total

    def cards(self, pixels):
        left, top = 15, 726
        strip = pixels[top:866, left:1070].astype(np.int16)
        brightness = strip.min(2)
        neutral = strip.max(2) - brightness < 54
        ink = (brightness > 115) & neutral
        joined = cv2.dilate(ink.astype(np.uint8), np.ones((5, 13), np.uint8))
        _, _, boxes, _ = cv2.connectedComponentsWithStats(joined)
        found = []
        unreadable = []
        for x, y, w, h, _ in boxes[1:]:
            if not (y > 1 and 15 <= w <= 53 and 34 <= h <= 62):
                continue
            window = np.s_[y:y+h, x:x+w]
            if np.median(strip[window].mean(2)) > 115:
                continue
            width = w - 12  # Horizontal dilation adds six pixels per side.
            distances = {value: 1.0 for value in self.glyphs}
            for threshold in (115, 135, 155, 175):
                mask = (brightness[window] > threshold) & neutral[window]
                yy, xx = np.where(mask)
                if len(xx) < 10 or yy.max() - yy.min() < 26:
                    continue
                glyph = self.normalize(mask[yy.min():yy.max()+1, xx.min():xx.max()+1])
                for value, template in self.glyphs.items():
                    if (value == 1 and width > 12) or (value != 1 and width < 8):
                        continue
                    distances[value] = min(distances[value], np.mean(glyph != template))
            best, second = sorted(distances, key=distances.get)[:2]
            center = int(left + x + w // 2), int(top + y + h // 2)
            if distances[best] > 0.26 or distances[second] - distances[best] < 0.032:
                unreadable.append(center)
            else:
                found.append(Card(best, center))
        if any(any(abs(y - card.center[1]) <= 12 for card in found) or (not found and y >= 765)
               for _, y in unreadable):
            raise RecognitionError("有手牌的点数无法可靠识别")
        return tuple(sorted(found, key=lambda card: card.center[0]))

    @staticmethod
    def viewports(image):
        box = content_box(image)
        initial = Viewport(box, image.size)
        yield initial
        left, top, right, bottom = box
        if (right - left) / (bottom - top) > 2.05:
            side = round((right - left) * 0.049)
            yield Viewport((left + side, top, right - side, bottom), image.size)

    def read(self, image):
        error = None
        frames = []
        for index, viewport in enumerate(self.viewports(image)):
            left, top, right, bottom = viewport.box
            aspect = (right - left) / (bottom - top)
            pixels = viewport.pixels(image)
            layouts = (True,) if index else (False, True) if aspect > 1.85 else (False,)
            for wide in layouts:
                try:
                    frame = self.read_pixels(pixels, wide, check_edge_layout=layouts == (False,))
                    frames.append(replace(frame, viewport=viewport))
                except RecognitionError as exc:
                    error = exc
        if len(frames) == 1:
            return frames[0]
        if frames:
            verified = []
            for frame in frames:
                try:
                    end = self.control(frame.pixels, "end")
                    if end is None or frame.wide != (end[1] < 550):
                        continue
                    self.read_round(frame)
                    self.read_hud(frame)
                except RecognitionError:
                    continue
                verified.append(frame)
            if len(verified) == 1:
                return verified[0]
            if len(verified) > 1:
                standard = []
                for frame in verified:
                    try:
                        self.read_hud(frame, allow_expanded_tasks=False)
                    except RecognitionError:
                        continue
                    standard.append(frame)
                if len(standard) == 1:
                    return standard[0]
            raise RecognitionError("检测到多个可能的游戏布局，无法唯一定位点击位置")
        raise error

    def read_frame(self, image, wide):
        return self.read_pixels(desktop_pixels(image), wide)

    def read_pixels(self, pixels, wide, *, check_edge_layout=False):
        if self.stage_rules_panel(pixels):
            raise RecognitionError("场地规则说明还在遮挡地图")
        if self.discard_prompt(pixels):
            raise RecognitionError("画面仍停在确认放弃手牌的弹窗")
        nodes = self.map_nodes(pixels, wide)
        # Some 16:9 captures use the wide HUD even though the aspect ratio alone suggests the narrow HUD.
        if check_edge_layout and any(node.x > 1045 for node in nodes):
            end = self.control(pixels, "end")
            if end is not None and end[1] < 550:
                wide = True
                nodes = self.map_nodes(pixels, wide)
        position = self.beam_position(pixels, nodes)
        beam_node = nodes[position]
        size = (31, 36) if wide else (30, 30)
        corridor = (
            max(290, beam_node.x - 35), max(210, beam_node.y - 220),
            min(1090, beam_node.x + 35), max(210, beam_node.y - 35),
        )
        if corridor[2] - corridor[0] >= size[0] and corridor[3] - corridor[1] >= size[1]:
            extra = [
                cand for cand in self.find_icons(pixels, corridor, size, 0.77, limit=1)
                if all(math.dist((cand.x, cand.y), (n.x, n.y)) > 28 for n in nodes)
            ]
            if extra:
                nodes = self._order_ring(nodes + tuple(extra))
                position = nodes.index(beam_node)
        return Frame(pixels, position, self.cards(pixels), nodes, wide)

    @staticmethod
    def beam_position(pixels, nodes):
        scores = []
        for index, node in enumerate(nodes):
            x, y = node.x, node.y
            field = pixels[y-103:y-25, x-23:x+24].astype(np.int16)
            red, green, blue = field.transpose(2, 0, 1)
            sides = np.maximum(blue[:, :8].mean(1), blue[:, -8:].mean(1))
            bright = ((blue > 198) & (blue-red > 32) & (green-red > 8) &
                      (blue > sides[:, None]+22))
            scores.append((np.count_nonzero(bright[:, 17:30]), index))
        (strength, position), (next_strength, _) = sorted(scores, reverse=True)[:2]
        if strength >= 85:
            if strength >= next_strength * 1.5:
                return position
        else:
            scores = []
            for index, node in enumerate(nodes):
                x, y = node.x, node.y
                # Inspect the shaft above the scenery to distinguish pale beams from blue crystals.
                field = pixels[y-150:y-80, x-23:x+24].astype(np.int16)
                red, green, blue = field.transpose(2, 0, 1)
                chroma = blue - red
                sides = np.maximum(np.median(chroma[:, :8], axis=1), np.median(chroma[:, -8:], axis=1))
                cyan = ((blue > 190) & (chroma >= 10) & (green-red > 1) &
                        (chroma > sides[:, None]+6))
                _, _, components, _ = cv2.connectedComponentsWithStats(cyan[:, 14:33].astype(np.uint8))
                area = max((area for _, _, width, height, area in components[1:]
                            if width >= 3 and height >= 28), default=0)
                scores.append((area, index))
            (strength, position), (next_strength, _) = sorted(scores, reverse=True)[:2]
            if strength >= 100 and strength >= next_strength * 1.5:
                return position
        raise RecognitionError("找不到唯一的蓝色位置光柱")

    @staticmethod
    def stage_rules_panel(pixels):
        center = pixels[:303, 475:970].min(2)
        for top in range(73, 143, 12):
            header = center[top:top+24, 95:425]
            body = center[top+40:top+160]
            if (np.mean(header > 222) > 0.66 and np.mean(body > 222) > 0.63
                    and np.count_nonzero(body < 105) >= 180):
                return True
        return False

    @staticmethod
    def match_glyph(ink, template, threshold, scales):
        """Return the center of a uniquely identified glyph, in image pixels."""
        h, w = template.shape
        matches = []
        for sx, sy in scales:
            width, height = round(w * sx), round(h * sy)
            if width > ink.shape[1] or height > ink.shape[0]:
                continue
            glyph = cv2.resize(template, (width, height), interpolation=cv2.INTER_NEAREST)
            scores = cv2.matchTemplate(ink, glyph, cv2.TM_CCOEFF_NORMED)
            for _ in range(2):
                _, score, _, (x, y) = cv2.minMaxLoc(scores)
                if score < threshold:
                    break
                matches.append((score, x + width // 2, y + height // 2))
                scores[max(0, y-height//2):y+height//2+1, max(0, x-width//2):x+width//2+1] = -1
        if not matches:
            return None
        score, x, y = max(matches)
        if any(score - other < 0.065 and math.dist((x, y), (cx, cy)) > max(12, w * 0.3)
               for other, cx, cy in matches):
            return None
        return x, y

    def control(self, pixels, name):
        left, top, right, bottom = CONTROL_REGIONS[name]
        template, brightness = self.controls[name]
        ink = (pixels[top:bottom, left:right].min(2) > brightness).astype(np.uint8)
        threshold = 0.65 if name == "close" else 0.51
        scales = ((1, 1), (.8, 1), (1.2, 1), (1, .8), (1, 1.2), (.8, .8), (1.2, 1.2),
                  (.68, 1), (1.36, 1), (1, .68), (.8, 1.2), (1.2, .8), (1, 1.3), (.9, 1.2),
                  (.9, 1.3), (1.1, 1.2))
        hit = self.match_glyph(ink, template, 0.76, ((1, 1),))
        if hit is None:
            hit = self.match_glyph(ink, template, threshold, scales)
        return (hit[0] + left, hit[1] + top) if hit is not None else None

    @staticmethod
    def combo_slots(pixels, cards):
        slots = []
        for card in cards:
            x, y = card.center
            crop = pixels[max(0, y-148):max(0, y-75), max(0, x-52):x+53].astype(np.int16)
            r, g, b = crop.transpose(2, 0, 1)
            blue = (b > 105) & (b-r > 55) & (b-g > 55)
            _, _, boxes, _ = cv2.connectedComponentsWithStats(blue.astype("uint8"))
            if any(w >= 74 and 24 <= h <= 39 and area >= 1250 and
                   np.count_nonzero(crop[y:y+h, 20:85].min(axis=2) > 195) >= 70
                   for _, y, w, h, area in boxes[1:]):
                slots.append(x)
        return tuple(slots)

    @staticmethod
    def selection(pixels):
        # A selected card lifts and exposes a broad pale face behind its digit.
        cards = []
        left, top = 10, 700
        bright = (pixels[top:840, left:1050].min(2) > 150).astype(np.uint8)
        _, _, boxes, _ = cv2.connectedComponentsWithStats(bright)
        for x, y, w, h, area in boxes[1:]:
            if not (48 <= w <= 125 and h >= 59 and area >= 0.55 * w * h):
                continue
            center = int(left + x + w // 2)
            crest = pixels[top+y-45:top+y+18, center-30:center+30].astype(np.int16)
            colored = (crest.max(2)-crest.min(2) > 85) & (crest.max(2) > 125)
            if colored.size and np.mean(colored) > 0.06:
                cards.append((center, int(top + y + h // 2)))
        if len(cards) > 1:
            raise RecognitionError("画面上有多张疑似选中的牌")
        return cards[0] if cards else None

    def discard_target(self, pixels):
        footer = pixels[465:820:4, 725:1435:4].astype(np.int16)
        if np.count_nonzero(footer[:, :, 0] - footer[:, :, 1] > 60) < 1100:
            return None
        target = self.control(pixels, "discard")
        if target is None:
            return None
        x, y = target
        button = pixels[y-12:y+13, x+65:x+110].astype(np.int16)
        if not button.size or np.mean(button[:, :, 0]-button[:, :, 1] > 60) < 0.65:
            return None
        ink = (pixels[405:443, 548:896].min(2) > 182).astype("uint8") * 255
        text = cv2.resize(ink, (87, 19), interpolation=cv2.INTER_AREA) > 50
        overlap = np.count_nonzero(text & self.discard_text)
        if overlap / max(1, np.count_nonzero(text | self.discard_text)) > 0.77:
            return target
        # A scaled or translated modal may move its title along with the button.
        region = (pixels[295:555, 330:1110].min(2) > 182).astype(np.uint8)
        template = cv2.resize(self.discard_text.astype(np.uint8), (348, 38), interpolation=cv2.INTER_NEAREST)
        scales = ((1, 1), (.8, 1), (1.2, 1), (1, .8), (1, 1.2), (.8, .8), (1.2, 1.2))
        if self.match_glyph(region, template, 0.49, scales) is not None:
            return target
        modal = pixels[330:560:4, 400:1040:4].astype(np.int16)
        if np.mean((modal[:, :, 2] - modal[:, :, 0] > 40) & (modal[:, :, 2] > 90)) >= 0.60:
            try:
                import winocr
                crop = Image.fromarray(np.where(pixels[395:495, 500:940].min(2) > 182, 0, 255).astype("uint8"))
                ocr_text = winocr.recognize_pil_sync(
                    ImageOps.expand(crop, 15, 255), lang="zh-Hans-CN"
                )["text"].replace(" ", "")
                if "放弃" in ocr_text or ("修缮" in ocr_text and "回合" in ocr_text):
                    return target
            except Exception:
                return None
        return None

    def discard_prompt(self, pixels):
        return self.discard_target(pixels) is not None


    def node_yield(self, gray, node, icon_height):
        """Read the yield printed under the current node.

        The digits sit below the icon, but how far below depends on the stage
        art, so their own ink is located first: a fixed window can clip the
        digits and match a neighboring number instead.
        """
        top = node.y + icon_height // 2 - 2
        region = gray[top:top+40, node.x-20:node.x+21] < 109
        _, _, boxes, _ = cv2.connectedComponentsWithStats(region.astype("uint8"))
        parts = [box for box in boxes[1:]
                 if 8 <= box[3] <= 26 and 2 <= box[2] <= 26 and box[4] >= 15]
        if not parts:
            return None
        tallest = max(parts, key=lambda box: box[4])
        band = [box for box in parts
                if min(tallest[1]+tallest[3], box[1]+box[3]) - max(tallest[1], box[1]) > box[3]//2]
        x0 = min(box[0] for box in band)
        x1 = max(box[0]+box[2] for box in band)
        y0 = min(box[1] for box in band)
        y1 = max(box[1]+box[3] for box in band)
        try:
            digits = self.hud_digits(region[y0:y1, x0:x1], 8)
        except RecognitionError:
            return None
        return int(digits) if digits.isdecimal() else None

    def read_hud(self, frame, *, allow_expanded_tasks=True):
        """Read visible task rows and their independent resource counters."""
        import winocr

        image = Image.fromarray(frame.pixels).convert("L")

        def ocr(box, threshold=None):
            crop = image.crop(box)
            if threshold is not None:
                crop = Image.fromarray(np.where(np.asarray(crop) < threshold, 0, 255).astype("uint8"))
            enlarged = crop.resize((crop.width*4, crop.height*4), Image.Resampling.LANCZOS)
            paper = ImageOps.expand(enlarged, 10, 255)
            return winocr.recognize_pil_sync(paper)["text"].replace(" ", "").replace("O", "0").replace("o", "0")

        def ratio(box):
            left, top, right, bottom = box
            variations = ((box, None), (box, 160), ((left-3, top-1, right+3, bottom+2), None),
                          ((left-3, top-1, right+3, bottom+2), 155), (box, 125))
            for region, threshold in variations:
                result = re.search(r"(\d+)/(\d+)", ocr(region, threshold))
                if result:
                    progress, limit = map(int, result.groups())
                    if 0 <= progress <= limit and limit > 0:
                        return progress, limit
            try:
                digits = self.hud_digits(gray[top:bottom, left:right] < 190, 7, slash=True)
                if re.fullmatch(r"\d+/[1-9]\d*", digits):
                    progress, limit = map(int, digits.split("/"))
                    if progress <= limit:
                        return progress, limit
            except RecognitionError:
                pass
            raise RecognitionError(f"无法识别任务栏数字，区域 {box}")

        gray = np.asarray(image)
        score_strip = gray[17:72 if frame.wide else 65, 1255:1382] < 145
        big = 26 if frame.wide else 22
        _, _, boxes, _ = cv2.connectedComponentsWithStats(score_strip.astype("uint8"))
        ends = [x+w for x, _, w, h, _ in boxes[1:] if h >= big and 5 <= w <= 38]
        if not ends:
            raise RecognitionError("找不到重建值的大号数字")
        split = int(max(ends))
        score_text = self.hud_digits(score_strip[:, :split], big)
        target_mask = score_strip[:, split:].copy()
        _, target_labels, target_boxes, _ = cv2.connectedComponentsWithStats(target_mask.astype("uint8"))
        for idx, (bx, _, bw, _, _) in enumerate(target_boxes[1:], 1):
            if bx + bw >= target_mask.shape[1] - 1:
                target_mask[target_labels == idx] = False
        target_text = self.hud_digits(target_mask, 11, slash=True)
        if not score_text.isdecimal() or not re.fullmatch(r"/[1-9]\d*", target_text):
            raise RecognitionError("无法识别当前重建值和总目标")
        score, target = int(score_text), int(target_text[1:])
        try:
            tasks = self.read_task_rows(frame, gray, ratio, score >= target, expanded=False)
        except RecognitionError:
            if not allow_expanded_tasks:
                raise
            tasks = self.read_task_rows(frame, gray, ratio, score >= target, expanded=True)
        current = frame.nodes[frame.position]
        base = 0 if current.blocked else self.node_yield(gray, current, 36 if frame.wide else 30)
        return score, target, tasks, base

    def read_task_rows(self, frame, gray, ratio, goal_met, *, expanded):
        box = (1095, 80, 1305, 345) if expanded else (1135, 80, 1293, 342 if frame.wide else 286)
        icons = self.find_icons(frame.pixels, box, (29, 35) if frame.wide else (29, 29),
                                0.78 if expanded else 0.88)
        rows = []
        for node in sorted(icons, key=lambda icon: (icon.y, icon.x)):
            if not rows or abs(rows[-1][0].y - node.y) > 21:
                rows.append([])
            rows[-1].append(node)
        if not rows:
            if goal_met:
                return []
            raise RecognitionError("未识别到右上角的任务")
        tasks = []
        for row in rows:
            values = {}
            for node in row:
                if node.resource in values:
                    raise RecognitionError("同一任务中识别到重复的资源图标")
                x, y = node.x, node.y
                center_y = min(item.y for item in row)
                progress, limit = ratio((x+26, center_y-17, x+(92 if expanded else 84), center_y+4))
                if not 0 <= progress <= limit or limit <= 0:
                    raise RecognitionError("识别出的任务进度超出范围")
                values[node.resource] = (progress, limit)
            y = round(sum(node.y for node in row) / len(row))
            if expanded:
                reward_strip = gray[max(0, y-14):y+14, 1392:1430] > 176
                _, reward_labels, reward_boxes, _ = cv2.connectedComponentsWithStats(reward_strip.astype("uint8"))
                reward_mask = np.zeros_like(reward_strip, dtype=bool)
                for idx, (rx, ry, rw, rh, _) in enumerate(reward_boxes[1:], 1):
                    if rx > 0 and ry > 0 and ry + rh < reward_strip.shape[0] and rx + rw < reward_strip.shape[1]:
                        reward_mask |= (reward_labels == idx)
                reward = self.hud_digits(reward_mask, 10)
            else:
                reward = self.hud_digits(gray[y-10:y+12, 1403:1421] > 176, 9)
            if not reward.isdecimal() or int(reward) <= 0:
                raise RecognitionError(f"无法识别第 {len(tasks)+1} 行任务奖励")
            tasks.append({"progress": values, "points": int(reward)})
        return tasks


def desktop_pixels(image):
    return np.asarray(image.convert("RGB").resize(SIZE, Image.Resampling.BILINEAR))


def confirm_selection(game, vision, viewport, card, action, timeout=1.25):
    control = "collect" if action == "combo" else action
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        pixels = viewport.pixels(game.screenshot())
        selected = vision.selection(pixels)
        if selected and abs(selected[0]-card.center[0]) < 36:
            point = vision.control(pixels, control)
            if point is not None:
                return viewport.target(point)
        time.sleep(0.12)
    raise RecognitionError("选牌后未能定位可点击的操作按钮")


class WindowsGame:
    def __init__(self, title, follow_focus=False, stop_file=None, stop_event=None):
        self.user = ctypes.WinDLL("user32", use_last_error=True)
        self.kernel = ctypes.WinDLL("kernel32")
        self.follow_focus = follow_focus
        self.stop_file = stop_file
        self.stop_event = stop_event
        self.pointer = None
        self.previous_dpi = None
        self.user.SetProcessDPIAware()
        self.user.FindWindowW.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR)
        self.user.FindWindowW.restype = wintypes.HWND
        self.user.GetForegroundWindow.restype = wintypes.HWND
        self.user.IsWindow.argtypes = (wintypes.HWND,)
        self.user.IsIconic.argtypes = (wintypes.HWND,)
        self.user.ShowWindowAsync.argtypes = (wintypes.HWND, ctypes.c_int)
        self.user.SetForegroundWindow.argtypes = (wintypes.HWND,)
        self.user.SetForegroundWindow.restype = wintypes.BOOL
        self.user.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
        self.user.GetWindowThreadProcessId.restype = wintypes.DWORD
        self.user.PeekMessageW.argtypes = (ctypes.POINTER(wintypes.MSG), wintypes.HWND,
                                          wintypes.UINT, wintypes.UINT, wintypes.UINT)
        self.user.AttachThreadInput.argtypes = (wintypes.DWORD, wintypes.DWORD, wintypes.BOOL)
        self.kernel.GetCurrentThreadId.restype = wintypes.DWORD
        self.user.WindowFromPoint.argtypes = (wintypes.POINT,)
        self.user.WindowFromPoint.restype = wintypes.HWND
        self.user.GetAncestor.argtypes = (wintypes.HWND, wintypes.UINT)
        self.user.GetAncestor.restype = wintypes.HWND
        self.user.GetClientRect.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.RECT))
        self.user.ClientToScreen.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.POINT))
        self.user.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(Input), ctypes.c_int)
        self.user.SendInput.restype = wintypes.UINT
        self.set_thread_dpi = getattr(self.user, "SetThreadDpiAwarenessContext", None)
        if self.set_thread_dpi is not None:
            self.set_thread_dpi.argtypes = (ctypes.c_void_p,)
            self.set_thread_dpi.restype = ctypes.c_void_p
        self.window = self.user.FindWindowW(None, title)
        if not self.window:
            raise RecognitionError(f"找不到游戏窗口 {title}")

    def __enter__(self):
        if self.set_thread_dpi is not None:
            self.previous_dpi = self.set_thread_dpi(ctypes.c_void_p(-4))  # Per-monitor aware V2.
        self.previous = self.user.GetForegroundWindow()
        try:
            self.ensure_foreground(timeout=10 if self.follow_focus else 2)
            self.bounds()
        except (RuntimeError, OSError, KeyboardInterrupt):
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_):
        try:
            if self.previous and self.previous != self.window and self.user.GetForegroundWindow() == self.window:
                if not self.try_foreground(self.previous):
                    print("Windows 未恢复启动前的窗口。", flush=True)
        finally:
            if self.previous_dpi is not None:
                self.set_thread_dpi(self.previous_dpi)
                self.previous_dpi = None

    def try_foreground(self, window):
        user = self.user
        foreground = user.GetForegroundWindow()
        if foreground == window:
            return True
        if not user.IsWindow(window):
            return False
        if user.IsIconic(window):
            user.ShowWindowAsync(window, 9)  # SW_RESTORE
        user.SetForegroundWindow(window)
        if user.GetForegroundWindow() == window:
            return True

        # A launcher started by the no-activate overlay may not own the
        # foreground input queue. Attach only for the activation request.
        user.PeekMessageW(ctypes.byref(wintypes.MSG()), None, 0, 0, 0)
        current_thread = self.kernel.GetCurrentThreadId()
        owners = dict.fromkeys(user.GetWindowThreadProcessId(hwnd, None)
                               for hwnd in (foreground, window) if hwnd)
        for owner in owners:
            if owner and owner != current_thread and user.AttachThreadInput(current_thread, owner, True):
                try:
                    user.SetForegroundWindow(window)
                finally:
                    user.AttachThreadInput(current_thread, owner, False)
                if user.GetForegroundWindow() == window:
                    return True
        return False

    def ensure_foreground(self, timeout):
        deadline = time.monotonic() + timeout
        while True:
            self.check_stop()
            if self.try_foreground(self.window):
                return
            if not self.user.IsWindow(self.window):
                raise RecognitionError("游戏窗口已关闭")
            if time.monotonic() >= deadline:
                raise RecognitionError("Windows 未将游戏窗口切到前台。请切到明日方舟窗口后重新开启。")
            time.sleep(0.2)

    def check_stop(self):
        if (self.user.GetAsyncKeyState(0x7B) & 0x8000 or
                self.stop_file is not None and self.stop_file.exists() or
                self.stop_event is not None and self.stop_event.is_set()):
            raise KeyboardInterrupt

    def bounds(self):
        self.check_stop()
        if self.follow_focus and self.user.GetForegroundWindow() != self.window:
            self.ensure_foreground(timeout=10)
        if self.user.GetForegroundWindow() != self.window:
            raise RecognitionError("Windows 未将游戏窗口切到前台。请切到明日方舟窗口后重试。")
        rect, origin = wintypes.RECT(), wintypes.POINT()
        if not self.user.GetClientRect(self.window, ctypes.byref(rect)) or not self.user.ClientToScreen(
            self.window, ctypes.byref(origin)
        ):
            raise RecognitionError("读取游戏窗口尺寸失败")
        if rect.right <= 0 or rect.bottom <= 0:
            raise RecognitionError("游戏窗口当前没有可读画面")
        return origin.x, origin.y, origin.x + rect.right, origin.y + rect.bottom

    def screenshot(self):
        return ImageGrab.grab(bbox=self.bounds(), all_screens=True)

    def send_mouse(self, flags, x=0, y=0):
        event = Input(0, MouseInput(x, y, 0, flags, 0, 0))
        ctypes.set_last_error(0)
        if self.user.SendInput(1, ctypes.byref(event), ctypes.sizeof(event)) != 1:
            raise RecognitionError(f"Windows 未接受鼠标输入（错误码 {ctypes.get_last_error()}）")

    def cursor_position(self):
        point = wintypes.POINT()
        if not self.user.GetCursorPos(ctypes.byref(point)):
            raise RecognitionError("无法读取鼠标位置")
        return point.x, point.y

    def yield_pointer(self):
        position = self.cursor_position()
        deadline = time.monotonic()
        if self.pointer is not None and position != self.pointer:
            deadline += 0.85
        while True:
            self.check_stop()
            current = self.cursor_position()
            held = any(self.user.GetAsyncKeyState(key) & 0x8000 for key in (1, 2))
            now = time.monotonic()
            if held or current != position:
                deadline = now + 0.85
                position = current
            if now >= deadline:
                return
            time.sleep(0.035)

    def screen_point(self, target):
        left, top, right, bottom = self.bounds()
        if (right-left, bottom-top) != target.client_size:
            raise RecognitionError("游戏窗口尺寸已改变，停止使用旧的点击位置")
        x, y = target.point
        if not (0 <= x < right-left and 0 <= y < bottom-top):
            raise RecognitionError("识别到的点击目标在窗口外")
        return left + x, top + y

    def move_pointer(self, target):
        self.yield_pointer()
        x, y = self.screen_point(target)
        hit = self.user.WindowFromPoint(wintypes.POINT(x, y))
        if self.user.GetAncestor(hit, 2) != self.window:
            raise RecognitionError("点击点被其他窗口遮挡")
        if not self.user.SetCursorPos(x, y):
            ox, oy, width, height = (self.user.GetSystemMetrics(i) for i in (76, 77, 78, 79))
            self.send_mouse(0xC001, round((x-ox+0.5)*65536/width),
                            round((y-oy+0.5)*65536/height))
            time.sleep(0.05)
        actual = self.cursor_position()
        if max(abs(actual[0]-x), abs(actual[1]-y)) > 2:
            raise RecognitionError("系统报告的鼠标位置与目标不符")
        self.pointer = actual

    def click(self, target):
        while True:
            self.move_pointer(target)
            time.sleep(0.08)
            current = self.screen_point(target)
            hit = self.user.WindowFromPoint(wintypes.POINT(*current))
            if self.user.GetAncestor(hit, 2) != self.window:
                raise RecognitionError("点击点被其他窗口遮挡")
            if self.cursor_position() == self.pointer and max(
                abs(a - b) for a, b in zip(current, self.pointer)
            ) <= 2:
                break
        self.send_mouse(0x0002)
        try:
            time.sleep(0.09)
        finally:
            self.send_mouse(0x0004)


def dismiss_stage_rules(game, vision, viewport, pixels):
    if not vision.stage_rules_panel(pixels):
        return pixels
    deadline = time.monotonic() + 4.0
    next_click = 0.0
    clicks = clear_frames = 0
    while time.monotonic() < deadline:
        if vision.stage_rules_panel(pixels):
            clear_frames = 0
            if clicks < 2 and time.monotonic() >= next_click:
                point = vision.control(pixels, "close")
                if point is not None:
                    game.click(viewport.target(point))
                    next_click = time.monotonic() + 0.9
                    clicks += 1
        else:
            clear_frames += 1
            if clear_frames == 2:
                print("【日志】已跳过场地规则说明，开始读取地图和手牌。", flush=True)
                return pixels
        time.sleep(0.12)
        pixels = viewport.pixels(game.screenshot())
    raise RecognitionError("未能关闭开局场地规则说明")


def confirm_discard_prompt(game, vision, viewport):
    deadline = time.monotonic() + 3.0
    next_click = 0.0
    clicks = clear_frames = 0
    while time.monotonic() < deadline:
        pixels = viewport.pixels(game.screenshot())
        point = vision.discard_target(pixels)
        if point is not None:
            clear_frames = 0
            if clicks < 2 and time.monotonic() >= next_click:
                game.click(viewport.target(point))
                clicks += 1
                next_click = time.monotonic() + 0.8
        else:
            clear_frames += 1
            if clear_frames == 2:
                if clicks:
                    print("【日志】已确认放弃剩余手牌，等待换回合。", flush=True)
                return
        time.sleep(0.09)
    raise RecognitionError("点击确认放弃后，弹窗仍未关闭")


def wait_for(game, vision, predicate, message, timeout=8, stable=True,
             skip_stage_rules=False, confirm_discard=False):
    deadline = time.monotonic() + timeout
    previous = None
    detail = ""
    while time.monotonic() < deadline:
        image = game.screenshot()
        if skip_stage_rules or confirm_discard:
            viewport = next(vision.viewports(image))
            pixels = viewport.pixels(image)
            if skip_stage_rules and vision.stage_rules_panel(pixels):
                dismiss_stage_rules(game, vision, viewport, pixels)
                previous = None
                continue
            if confirm_discard and vision.discard_prompt(pixels):
                confirm_discard_prompt(game, vision, viewport)
                previous = None
                continue
        try:
            frame = vision.read(image)
            detail = f"位置 {frame.position}，手牌 {frame.hand}"
            if predicate(frame):
                if not stable or (
                    previous is not None and frame.position == previous.position
                    and frame.hand == previous.hand and same_map(previous, frame)
                    and len(frame.cards) == len(previous.cards)
                    and all(abs(a.center[0] - b.center[0]) <= 8
                            for a, b in zip(previous.cards, frame.cards))
                ):
                    return frame
                previous = frame
            else:
                previous = None
        except RecognitionError as exc:
            detail = str(exc)
            previous = None
        time.sleep(0.14)
    raise RecognitionError(f"{message}。最后读数：{detail}")


def execute_round(game, vision, frame, action, probe_move=False):
    expected = Counter(frame.hand)
    expected[action.card] -= 1
    expected_hand = tuple(sorted(expected.elements()))
    for attempt in range(2):
        live = wait_for(
            game, vision,
            lambda new: new.position == frame.position and new.hand == frame.hand and new.settled_cards,
            "点击前等待手牌稳定", timeout=2.5,
        )
        frame = live
        card = next((card for card in frame.cards if card.value == action.card), None)
        if card is None:
            raise RecognitionError(f"找不到需要使用的 {action.card} 点牌")
        viewport = frame.viewport
        game.click(viewport.target(card.center))
        try:
            button = confirm_selection(game, vision, viewport, card, action.kind)
            break
        except RecognitionError:
            image = game.screenshot()
            selected = vision.selection(viewport.pixels(image))
            if selected:
                if abs(selected[0]-card.center[0]) > 43:
                    raise
                game.click(viewport.target(selected))
            fresh = wait_for(game, vision, lambda new: new.position == frame.position
                             and new.hand == frame.hand and new.settled_cards,
                             "未能确认选牌失败后的手牌", timeout=1.8, stable=False)
            if action.kind != "move" and same_layout(frame, fresh) and fresh.nodes[fresh.position].blocked:
                fresh = wait_for(
                    game, vision, lambda new: new.hand == fresh.hand and new.settled_cards
                    and new.position == fresh.position and same_map(fresh, new),
                    "未能确认当前位置的耗尽标记", timeout=1.8,
                )
                raise GatherUnavailable(fresh) from None
            if attempt:
                if probe_move:
                    raise MoveUnavailable(fresh) from None
                raise
            frame = fresh
    game.click(button)
    unexpected = None
    unchanged_since = 0.0
    source = frame.nodes[frame.position]

    def confirmed(new):
        nonlocal unexpected, unchanged_since
        if new.hand != expected_hand or not new.settled_cards or vision.selection(new.pixels) is not None:
            unexpected = None
            return False
        if new.position == action.position and same_layout(frame, new):
            unexpected = None
            return True
        # Re-read the map when the card was consumed but our predicted
        # destination does not match. The click has already taken effect.
        if action.kind != "move" or len(new.nodes) < len(frame.nodes):
            unexpected = None
            return False
        dest = new.nodes[new.position]
        if math.hypot(source.x - dest.x, source.y - dest.y) <= 24:
            unexpected = None
            return False
        now = time.monotonic()
        if unexpected is None or unexpected.position != new.position or not same_layout(unexpected, new):
            unexpected, unchanged_since = new, now
        return now - unchanged_since >= 0.7

    result = wait_for(
        game, vision, confirmed,
        f"点击后，预期位置 {action.position}、手牌 {expected_hand} 未确认",
    )
    if unexpected is not None:
        print(f"【日志】{action.card} 点牌已消耗。重新识别后确认当前位置为 {result.position} 号点，按剩余手牌继续规划。", flush=True)
    return result


def end_round(game, vision, frame, expected_round=None):
    viewport = frame.viewport
    pixels = viewport.pixels(game.screenshot())
    if vision.discard_prompt(pixels):
        confirm_discard_prompt(game, vision, viewport)
        return
    point = vision.control(pixels, "end")
    if point is None:
        raise RecognitionError("没有识别到「结束回合」按钮")
    x, y = point

    def marker(pixels):
        band = pixels[y-101:y-36] if frame.wide else pixels[y-82:y-28]
        return band[:, x-62:x+46].min(axis=2) < 95

    old_round = marker(frame.pixels)

    def advanced(pixels):
        if np.count_nonzero(old_round != marker(pixels)) <= 50:
            return False
        if expected_round is None:
            return not frame.hand
        try:
            return vision.read_round(replace(frame, pixels=pixels)) == expected_round
        except RecognitionError:
            return False

    game.click(viewport.target(point))
    deadline = time.monotonic() + 1.6
    while time.monotonic() < deadline:
        image = game.screenshot()
        pixels = viewport.pixels(image)
        if vision.discard_prompt(pixels):
            confirm_discard_prompt(game, vision, viewport)
            return
        if advanced(pixels):
            return
        time.sleep(0.09)

    # Retry only while the old round is demonstrably still on screen.
    try:
        unchanged = vision.read(image)
        if (np.count_nonzero(old_round != marker(unchanged.pixels)) <= 50
                and unchanged.hand == frame.hand and unchanged.position == frame.position
                and same_map(frame, unchanged) and vision.selection(unchanged.pixels) is None):
            point = vision.control(unchanged.pixels, "end")
            if point is not None:
                game.click(unchanged.viewport.target(point))
    except RecognitionError:
        pass
    deadline = time.monotonic() + 0.8
    while time.monotonic() < deadline:
        pixels = viewport.pixels(game.screenshot())
        if vision.discard_prompt(pixels):
            confirm_discard_prompt(game, vision, viewport)
            return
        if advanced(pixels):
            return
        time.sleep(0.09)


def deal_next(game, vision, frame, expected_round):
    end_round(game, vision, frame, expected_round)

    def next_deal(new):
        return (bool(new.cards) and new.settled_cards and vision.selection(new.pixels) is None
                and vision.read_round(new) == expected_round)

    return wait_for(game, vision, next_deal, "未确认新回合、地图及新手牌", confirm_discard=True)
