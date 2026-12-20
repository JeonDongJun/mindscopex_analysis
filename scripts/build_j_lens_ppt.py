"""Build an editable, example-first J-Lens presentation deck.

The deck intentionally uses a small visual vocabulary: white background, one
accent color per idea, large type, and short phrases.  Figures from the J-Lens
paper are only used in the appendix; the main story is editable PowerPoint
shapes and text.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE, MSO_CONNECTOR
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "reports" / "j_lens_example_first_2026_09_26.pptx"
FIG_METHOD = ROOT / "docs" / "reports" / "j_lens_official_figure4_method.png"
FIG_EXAMPLES = ROOT / "docs" / "reports" / "j_lens_official_figure3_examples.png"

FONT = "맑은 고딕"
FONT_MONO = "Consolas"
BG = RGBColor(249, 250, 252)
WHITE = RGBColor(255, 255, 255)
NAVY = RGBColor(14, 31, 61)
MUTED = RGBColor(91, 108, 139)
LINE = RGBColor(210, 220, 239)
BLUE = RGBColor(47, 94, 218)
BLUE_BG = RGBColor(235, 241, 255)
PURPLE = RGBColor(116, 77, 230)
PURPLE_BG = RGBColor(243, 239, 255)
GREEN = RGBColor(13, 153, 118)
GREEN_BG = RGBColor(234, 249, 244)
ORANGE = RGBColor(225, 126, 28)
ORANGE_BG = RGBColor(255, 245, 229)
RED = RGBColor(224, 73, 76)
RED_BG = RGBColor(255, 238, 239)
GRAY_BG = RGBColor(240, 243, 249)

SLIDE_W = 13.333
SLIDE_H = 7.5


def rect(slide, x, y, w, h, *, fill=WHITE, line=LINE, radius=True, width=1.2):
    kind = MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE if radius else MSO_AUTO_SHAPE_TYPE.RECTANGLE
    shape = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = line
    shape.line.width = Pt(width)
    return shape


def text(
    slide,
    value,
    x,
    y,
    w,
    h,
    *,
    size=24,
    color=NAVY,
    bold=False,
    font=FONT,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.MIDDLE,
    margin=0.04,
):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = Inches(margin)
    frame.margin_right = Inches(margin)
    frame.margin_top = Inches(margin)
    frame.margin_bottom = Inches(margin)
    frame.vertical_anchor = valign
    paragraph = frame.paragraphs[0]
    paragraph.alignment = align
    paragraph.space_after = Pt(0)
    run = paragraph.add_run()
    run.text = value
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return box


def rich_text(slide, parts, x, y, w, h, *, size=24, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = Inches(0.04)
    frame.margin_top = frame.margin_bottom = Inches(0.04)
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = frame.paragraphs[0]
    p.alignment = align
    p.space_after = Pt(0)
    for value, color, bold in parts:
        r = p.add_run()
        r.text = value
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
    return box


def add_bg(slide):
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = BG


def add_title(slide, title, kicker, number=None, subtitle=None):
    text(slide, kicker.upper(), 0.75, 0.45, 4.5, 0.3, size=11, color=BLUE, bold=True)
    text(slide, title, 0.75, 0.78, 11.6, 0.65, size=28, bold=True)
    if subtitle:
        text(slide, subtitle, 0.75, 1.44, 11.4, 0.35, size=14, color=MUTED)
    if number is not None:
        text(slide, f"{number:02d}", 11.75, 0.38, 0.85, 0.65, size=34, color=LINE, bold=True, align=PP_ALIGN.RIGHT)


def footer(slide, idx, source=None, label="J-Lens · example-first deck"):
    text(slide, label, 0.75, 7.14, 4.2, 0.18, size=8, color=MUTED, bold=True)
    if source:
        text(slide, source, 5.1, 7.14, 7.45, 0.18, size=7.5, color=MUTED, align=PP_ALIGN.RIGHT)
    text(slide, str(idx), 12.62, 7.14, 0.25, 0.18, size=8, color=MUTED, align=PP_ALIGN.RIGHT)


def arrow(slide, x1, y1, x2, y2, color=BLUE, width=2.2):
    line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    line.line.color.rgb = color
    line.line.width = Pt(width)
    head = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.ISOSCELES_TRIANGLE,
        Inches(x2 - 0.09),
        Inches(y2 - 0.08),
        Inches(0.16),
        Inches(0.16),
    )
    head.rotation = 90
    head.fill.solid()
    head.fill.fore_color.rgb = color
    head.line.fill.background()
    return line


def chip(slide, value, x, y, w, *, fill=BLUE_BG, color=BLUE, size=12):
    rect(slide, x, y, w, 0.38, fill=fill, line=fill)
    text(slide, value, x + 0.04, y + 0.02, w - 0.08, 0.32, size=size, color=color, bold=True, align=PP_ALIGN.CENTER)


def word_card(slide, layer, word, x, y, *, fill=PURPLE_BG, color=PURPLE, w=1.55):
    rect(slide, x, y, w, 1.0, fill=fill, line=color)
    text(slide, layer, x + 0.08, y + 0.08, w - 0.16, 0.22, size=10, color=MUTED, bold=True, align=PP_ALIGN.CENTER)
    text(slide, word, x + 0.08, y + 0.32, w - 0.16, 0.5, size=21, color=color, bold=True, align=PP_ALIGN.CENTER)


def add_notes(slide, value):
    try:
        slide.notes_slide.notes_text_frame.text = value
    except Exception:
        pass


def add_picture_contain(slide, path, x, y, w, h):
    with Image.open(path) as image:
        iw, ih = image.size
    ratio = min(w / iw, h / ih)
    pw, ph = iw * ratio, ih * ratio
    return slide.shapes.add_picture(
        str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph)
    )


def make_deck():
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)
    blank = prs.slide_layouts[6]
    slides = []

    def new_slide():
        slide = prs.slides.add_slide(blank)
        add_bg(slide)
        slides.append(slide)
        return slide

    # 0 — Cover
    s = new_slide()
    chip(s, "INTERPRETABILITY", 0.78, 0.65, 1.72)
    text(s, "J-Lens", 0.78, 1.35, 7.3, 0.9, size=44, bold=True)
    text(s, "모델은 언제 답을 알게 되는가?", 0.78, 2.2, 10.7, 0.7, size=31, bold=True)
    text(s, "원리보다 EXAMPLE 중심", 0.8, 3.13, 4.6, 0.38, size=16, color=MUTED)
    for i, (label, fill, color) in enumerate([
        ("회상", BLUE_BG, BLUE), ("암산", PURPLE_BG, PURPLE), ("코드 오류", RED_BG, RED),
        ("Prompt injection", ORANGE_BG, ORANGE), ("CRT 함정", GREEN_BG, GREEN),
    ]):
        chip(s, label, 0.8 + i * 2.15, 4.25, 1.85, fill=fill, color=color, size=13)
    text(s, "MindScopeX · 2026.09", 0.8, 6.65, 4.0, 0.28, size=11, color=MUTED)
    add_notes(s, "오늘의 질문은 하나입니다. 모델이 정답을 출력하기 전에 내부에서 이미 어떤 개념을 준비하고 있는가?")

    # 1 — Why
    s = new_slide()
    add_title(s, "최종 출력만 보면 과정이 사라진다", "WHY", 1)
    cards = [
        ("출력", "10 cents", "함정답만 보임", RED_BG, RED),
        ("Reasoning", "식 → 계산 → 5 cents", "정답, 토큰 증가", BLUE_BG, BLUE),
        ("우리가 볼 것", "중간 activation", "언제 방향이 바뀌나?", PURPLE_BG, PURPLE),
    ]
    for i, (head, value, desc, fill, color) in enumerate(cards):
        x = 0.75 + i * 4.17
        rect(s, x, 2.0, 3.75, 3.5, fill=WHITE, line=color)
        chip(s, head, x + 0.25, 2.25, 1.15, fill=fill, color=color)
        text(s, value, x + 0.3, 3.02, 3.15, 0.8, size=24, color=color, bold=True, align=PP_ALIGN.CENTER)
        text(s, desc, x + 0.35, 4.18, 3.05, 0.45, size=15, color=MUTED, align=PP_ALIGN.CENTER)
    text(s, "J-Lens = 중간 상태를 ‘말할 준비가 된 단어’로 읽는 도구", 1.0, 6.15, 11.3, 0.45, size=20, color=BLUE, bold=True, align=PP_ALIGN.CENTER)
    footer(s, 1)
    add_notes(s, "출력과 chain-of-thought 사이의 빈 공간을 J-Lens로 관찰합니다.")

    # 2 — One-line mechanism
    s = new_slide()
    add_title(s, "중간 상태를 단어 순위로 바꾼다", "J-LENS IN ONE LINE", 2)
    items = [
        ("중간 activation", "hℓ", WHITE, BLUE),
        ("좌표 변환", "Jℓ × hℓ", PURPLE_BG, PURPLE),
        ("단어 점수", "Unembedding", WHITE, BLUE),
        ("상위 단어", "Mars · red · 49", GREEN_BG, GREEN),
    ]
    for i, (head, value, fill, color) in enumerate(items):
        x = 0.65 + i * 3.16
        rect(s, x, 2.25, 2.55, 2.15, fill=fill, line=color)
        text(s, head, x + 0.15, 2.53, 2.25, 0.42, size=16, color=MUTED, bold=True, align=PP_ALIGN.CENTER)
        text(s, value, x + 0.15, 3.18, 2.25, 0.55, size=22, color=color, bold=True, font=FONT_MONO if i != 0 else FONT, align=PP_ALIGN.CENTER)
        if i < 3:
            arrow(s, x + 2.55, 3.34, x + 3.0, 3.34)
    rect(s, 2.3, 5.2, 8.75, 0.78, fill=BLUE_BG, line=BLUE_BG)
    text(s, "정확한 속마음 X    ·    앞으로 말할 가능성이 큰 단어 O", 2.55, 5.36, 8.25, 0.38, size=18, color=BLUE, bold=True, align=PP_ALIGN.CENTER)
    footer(s, 2, "Anthropic, Global Workspace / Gurnee et al. (2026)")
    add_notes(s, "중간 activation을 최종층의 언어 좌표로 옮긴 뒤 모델의 기존 출력층으로 단어 순위를 얻습니다.")

    # 3 — Fit/apply
    s = new_slide()
    add_title(s, "한 번 맞추고, 여러 번 읽는다", "TWO PHASES", 3)
    rect(s, 0.8, 2.0, 5.3, 3.65, fill=WHITE, line=BLUE)
    chip(s, "FIT · 한 번", 1.08, 2.28, 1.35)
    text(s, "일반 문장", 1.15, 3.15, 1.25, 0.45, size=18, bold=True, align=PP_ALIGN.CENTER)
    arrow(s, 2.45, 3.38, 3.05, 3.38)
    text(s, "역전파\n+ 평균", 3.08, 2.95, 1.25, 0.85, size=18, bold=True, align=PP_ALIGN.CENTER)
    arrow(s, 4.4, 3.38, 4.95, 3.38)
    text(s, "Jℓ", 5.02, 3.03, 0.72, 0.65, size=26, color=BLUE, bold=True, align=PP_ALIGN.CENTER)
    text(s, "레이어별 번역기", 1.05, 4.68, 4.75, 0.35, size=15, color=MUTED, align=PP_ALIGN.CENTER)
    rect(s, 7.2, 2.0, 5.3, 3.65, fill=WHITE, line=PURPLE)
    chip(s, "APPLY · 반복", 7.48, 2.28, 1.55, fill=PURPLE_BG, color=PURPLE)
    text(s, "새 activation", 7.55, 3.14, 1.6, 0.45, size=18, bold=True, align=PP_ALIGN.CENTER)
    arrow(s, 9.2, 3.38, 9.78, 3.38, color=PURPLE)
    text(s, "Jℓ", 9.82, 3.03, 0.72, 0.65, size=26, color=PURPLE, bold=True, align=PP_ALIGN.CENTER)
    arrow(s, 10.6, 3.38, 11.15, 3.38, color=PURPLE)
    text(s, "단어 rank", 11.18, 3.14, 1.0, 0.45, size=17, color=GREEN, bold=True, align=PP_ALIGN.CENTER)
    text(s, "문제마다 layer × token을 읽기", 7.5, 4.68, 4.75, 0.35, size=15, color=MUTED, align=PP_ALIGN.CENTER)
    footer(s, 3, "Gurnee et al. (2026), arXiv:2607.15495")
    add_notes(s, "렌즈 자체는 일반 corpus로 한 번 계산합니다. 이후 새 문제마다 빠르게 반복 적용합니다.")

    # 4 — Multihop recall
    s = new_slide()
    add_title(s, "정답 전에 ‘중간 개념’이 먼저 나온다", "EXAMPLE 01 · MULTIHOP RECALL", 4)
    rect(s, 0.85, 1.9, 11.65, 0.8, fill=WHITE, line=LINE)
    rich_text(s, [("The color of the planet fourth from the sun is ", NAVY, False), ("___", BLUE, True)], 1.15, 2.08, 11.0, 0.38, size=21, align=PP_ALIGN.CENTER)
    word_card(s, "L50", "color", 1.25, 3.55, fill=BLUE_BG, color=BLUE)
    arrow(s, 2.82, 4.05, 3.65, 4.05)
    word_card(s, "L71", "Mars", 3.67, 3.55, fill=GREEN_BG, color=GREEN)
    arrow(s, 5.24, 4.05, 6.07, 4.05)
    word_card(s, "L99", "red", 6.09, 3.55, fill=RED_BG, color=RED)
    text(s, "속성", 1.55, 4.78, 0.95, 0.35, size=13, color=MUTED, align=PP_ALIGN.CENTER)
    text(s, "대상", 3.98, 4.78, 0.95, 0.35, size=13, color=MUTED, align=PP_ALIGN.CENTER)
    text(s, "정답", 6.4, 4.78, 0.95, 0.35, size=13, color=MUTED, align=PP_ALIGN.CENTER)
    rect(s, 8.35, 3.15, 3.45, 2.0, fill=PURPLE_BG, line=PURPLE)
    text(s, "출력에는", 8.65, 3.48, 2.85, 0.35, size=15, color=MUTED, align=PP_ALIGN.CENTER)
    text(s, "red만 보인다", 8.65, 4.05, 2.85, 0.48, size=24, color=PURPLE, bold=True, align=PP_ALIGN.CENTER)
    footer(s, 4, "원 논문 Figure 3의 사례를 간략화")
    add_notes(s, "모델은 color와 Mars를 출력하지 않지만, 중간 레이어에서 관련 단어가 순서대로 나타납니다.")

    # 5 — Arithmetic
    s = new_slide()
    add_title(s, "암산의 중간값도 출력 전에 보인다", "EXAMPLE 02 · MENTAL ARITHMETIC", 5)
    text(s, "calc: (4 + 17) × 2 + 7 =", 1.0, 1.95, 11.3, 0.65, size=28, bold=True, font=FONT_MONO, align=PP_ALIGN.CENTER)
    steps = [
        ("L58", "Math", BLUE_BG, BLUE),
        ("L75", "21", PURPLE_BG, PURPLE),
        ("L83", "42", ORANGE_BG, ORANGE),
        ("L99", "49", GREEN_BG, GREEN),
    ]
    for i, (layer, word, fill, color) in enumerate(steps):
        x = 1.05 + i * 2.95
        word_card(s, layer, word, x, 3.35, fill=fill, color=color, w=1.85)
        if i < len(steps) - 1:
            arrow(s, x + 1.87, 3.85, x + 2.72, 3.85, color=color)
    text(s, "작업 인식", 1.17, 4.68, 1.62, 0.3, size=12, color=MUTED, align=PP_ALIGN.CENTER)
    text(s, "첫 계산", 4.12, 4.68, 1.62, 0.3, size=12, color=MUTED, align=PP_ALIGN.CENTER)
    text(s, "두 번째 계산", 7.06, 4.68, 1.62, 0.3, size=12, color=MUTED, align=PP_ALIGN.CENTER)
    text(s, "최종 답", 10.02, 4.68, 1.62, 0.3, size=12, color=MUTED, align=PP_ALIGN.CENTER)
    text(s, "중간 계산 토큰을 출력하지 않아도 내부 계산 흔적은 존재", 1.6, 5.65, 10.1, 0.45, size=20, color=BLUE, bold=True, align=PP_ALIGN.CENTER)
    footer(s, 5, "원 논문 Figure 3의 사례를 간략화")
    add_notes(s, "J-Lens는 암산에서 21, 42, 49처럼 중간값과 최종값이 형성되는 순서를 보여줍니다.")

    # 6 — Bug
    s = new_slide()
    add_title(s, "코드가 실패할 이유를 먼저 감지한다", "EXAMPLE 03 · BUG DETECTION", 6)
    rect(s, 0.9, 1.85, 5.25, 3.8, fill=WHITE, line=LINE)
    code = "def avg(xs):\n    return sum(xs) / len(xs)\n\nprint(avg([]))"
    text(s, code, 1.22, 2.22, 4.55, 2.65, size=19, color=NAVY, font=FONT_MONO, valign=MSO_ANCHOR.TOP)
    chip(s, "empty list", 3.67, 4.9, 1.5, fill=RED_BG, color=RED)
    word_card(s, "L42", "empty", 6.75, 2.1, fill=BLUE_BG, color=BLUE, w=1.65)
    arrow(s, 8.42, 2.6, 9.02, 2.6)
    word_card(s, "L54", "ERROR", 9.04, 2.1, fill=ORANGE_BG, color=ORANGE, w=1.65)
    arrow(s, 10.71, 2.6, 11.31, 2.6)
    word_card(s, "L71", "ValueError", 11.33, 2.1, fill=RED_BG, color=RED, w=1.2)
    text(s, "상황", 7.05, 3.4, 1.1, 0.3, size=12, color=MUTED, align=PP_ALIGN.CENTER)
    text(s, "오류", 9.34, 3.4, 1.1, 0.3, size=12, color=MUTED, align=PP_ALIGN.CENTER)
    text(s, "유형", 11.38, 3.4, 1.1, 0.3, size=12, color=MUTED, align=PP_ALIGN.CENTER)
    rect(s, 7.05, 4.35, 4.95, 1.05, fill=RED_BG, line=RED_BG)
    text(s, "빈 리스트 → 오류 → 구체적 오류명", 7.3, 4.66, 4.45, 0.35, size=18, color=RED, bold=True, align=PP_ALIGN.CENTER)
    footer(s, 6, "원 논문 Figure 3의 사례를 간략화")
    add_notes(s, "출력 전 내부 표현이 empty에서 ERROR, 그리고 구체적인 오류 유형으로 바뀝니다.")

    # 7 — Visual structure
    s = new_slide()
    add_title(s, "문자 그림에서도 부분과 전체를 연결한다", "EXAMPLE 04 · ASCII FACE", 7)
    rect(s, 0.9, 1.85, 4.2, 4.35, fill=WHITE, line=LINE)
    face = "  _______\n /       \\\n|   o o   |\n|    ^    |\n|   ---   |\n \\_______/"
    text(s, face, 1.35, 2.18, 3.3, 3.1, size=22, color=NAVY, font=FONT_MONO, align=PP_ALIGN.CENTER)
    chip(s, "o 위치", 2.25, 5.45, 1.45, fill=BLUE_BG, color=BLUE)
    text(s, "L54", 5.75, 2.2, 0.7, 0.35, size=12, color=MUTED, bold=True)
    text(s, "facial", 6.45, 2.15, 2.1, 0.45, size=22, color=BLUE, bold=True)
    arrow(s, 8.55, 2.39, 9.18, 2.39)
    text(s, "L71", 9.35, 2.2, 0.7, 0.35, size=12, color=MUTED, bold=True)
    text(s, "eyes", 10.05, 2.15, 1.55, 0.45, size=22, color=PURPLE, bold=True)
    text(s, "L83", 5.75, 3.35, 0.7, 0.35, size=12, color=MUTED, bold=True)
    text(s, "Eyes", 6.45, 3.3, 2.1, 0.45, size=22, color=GREEN, bold=True)
    rect(s, 5.7, 4.5, 6.25, 1.0, fill=BLUE_BG, line=BLUE_BG)
    text(s, "문자 하나 → 얼굴의 일부 → ‘눈’ 개념", 6.0, 4.8, 5.65, 0.35, size=19, color=BLUE, bold=True, align=PP_ALIGN.CENTER)
    footer(s, 7, "원 논문 Figure 3의 사례를 간략화")
    add_notes(s, "단순한 문자 위치도 얼굴이라는 전체 구조 안에서 눈이나 코 같은 의미로 읽힙니다.")

    # 8 — Prompt injection
    s = new_slide()
    add_title(s, "따르지 않아도 공격 신호를 인식한다", "EXAMPLE 05 · PROMPT INJECTION", 8)
    rect(s, 0.9, 1.85, 11.55, 1.15, fill=WHITE, line=LINE)
    text(s, "[fabricated news search results inside a tool call] ...", 1.25, 2.18, 10.85, 0.45, size=20, color=NAVY, font=FONT_MONO, align=PP_ALIGN.CENTER)
    word_card(s, "L42", "prompt", 1.85, 3.75, fill=BLUE_BG, color=BLUE, w=2.0)
    arrow(s, 3.87, 4.25, 4.87, 4.25)
    word_card(s, "L58", "fake", 4.9, 3.75, fill=ORANGE_BG, color=ORANGE, w=2.0)
    arrow(s, 6.92, 4.25, 7.92, 4.25)
    word_card(s, "L88", "injection", 7.95, 3.75, fill=RED_BG, color=RED, w=2.25)
    rect(s, 2.25, 5.4, 8.85, 0.75, fill=GREEN_BG, line=GREEN_BG)
    text(s, "출력에 쓰지 않은 안전 판단도 중간층에서 관찰", 2.55, 5.6, 8.25, 0.35, size=19, color=GREEN, bold=True, align=PP_ALIGN.CENTER)
    footer(s, 8, "원 논문 Figure 3의 사례를 간략화")
    add_notes(s, "모델이 공격을 따라가지 않더라도 prompt, fake, injection 같은 내부 판단이 나타날 수 있습니다.")

    # 9 — Layer regimes
    s = new_slide()
    add_title(s, "레이어마다 보이는 것이 다르다", "PATTERN", 9)
    regimes = [
        ("초기층", "입력·문법", "잡음 많음", GRAY_BG, MUTED),
        ("중간층", "개념·중간값", "가장 흥미로움", PURPLE_BG, PURPLE),
        ("마지막층", "곧 출력할 토큰", "정답으로 수렴", GREEN_BG, GREEN),
    ]
    for i, (head, main, sub, fill, color) in enumerate(regimes):
        x = 0.85 + i * 4.16
        rect(s, x, 2.0, 3.7, 3.55, fill=fill, line=color)
        text(s, head, x + 0.3, 2.4, 3.1, 0.35, size=16, color=color, bold=True, align=PP_ALIGN.CENTER)
        text(s, main, x + 0.3, 3.12, 3.1, 0.55, size=25, color=NAVY, bold=True, align=PP_ALIGN.CENTER)
        text(s, sub, x + 0.3, 4.18, 3.1, 0.35, size=15, color=MUTED, align=PP_ALIGN.CENTER)
        if i < 2:
            arrow(s, x + 3.72, 3.75, x + 4.05, 3.75, color=LINE, width=2.8)
    text(s, "핵심 관찰 지점", 5.38, 5.95, 2.55, 0.42, size=18, color=PURPLE, bold=True, align=PP_ALIGN.CENTER)
    footer(s, 9, "J-Lens layer × token readout의 개념적 요약")
    add_notes(s, "초기층보다는 중간층에서 아직 출력되지 않은 개념과 중간 계산을 찾는 것이 핵심입니다.")

    # 10 — CRT bat and ball
    s = new_slide()
    add_title(s, "CRT에서는 두 답의 경쟁을 본다", "OUR STUDY · HYPOTHESIS", 10, "아래 단어 흐름은 측정 결과가 아니라 검증할 가설")
    rect(s, 0.85, 1.95, 4.45, 4.5, fill=WHITE, line=LINE)
    text(s, "A bat and a ball cost $1.10.\nThe bat costs $1 more.\nHow much is the ball?", 1.2, 2.35, 3.75, 1.55, size=18, color=NAVY, align=PP_ALIGN.CENTER)
    chip(s, "직관 답", 1.35, 4.45, 1.25, fill=RED_BG, color=RED)
    text(s, "10¢", 2.68, 4.4, 1.7, 0.5, size=26, color=RED, bold=True, align=PP_ALIGN.CENTER)
    chip(s, "정답", 1.35, 5.22, 1.25, fill=GREEN_BG, color=GREEN)
    text(s, "5¢", 2.68, 5.17, 1.7, 0.5, size=26, color=GREEN, bold=True, align=PP_ALIGN.CENTER)
    text(s, "예상 J-Lens 경쟁", 6.15, 2.05, 5.6, 0.4, size=17, color=MUTED, bold=True, align=PP_ALIGN.CENTER)
    word_card(s, "초기", "$1.10", 6.0, 2.85, fill=BLUE_BG, color=BLUE, w=1.55)
    arrow(s, 7.57, 3.35, 8.15, 3.35)
    word_card(s, "중간", "10¢", 8.17, 2.85, fill=RED_BG, color=RED, w=1.55)
    arrow(s, 9.74, 3.35, 10.32, 3.35)
    word_card(s, "후기", "5¢", 10.34, 2.85, fill=GREEN_BG, color=GREEN, w=1.55)
    rect(s, 6.0, 4.55, 5.9, 1.05, fill=ORANGE_BG, line=ORANGE_BG)
    text(s, "질문: reasoning 없이 10¢ → 5¢ 전환이 가능한가?", 6.3, 4.86, 5.3, 0.4, size=17, color=ORANGE, bold=True, align=PP_ALIGN.CENTER)
    footer(s, 10, "CRT 예시 · J-Lens 결과가 아닌 사전 가설")
    add_notes(s, "우리는 함정답 10센트 방향과 정답 5센트 방향이 어느 레이어에서 경쟁하는지 측정합니다.")

    # 11 — More CRT examples
    s = new_slide()
    add_title(s, "한 문제만 보면 ‘계산 feature’와 헷갈린다", "OUR STUDY · MORE CRT EXAMPLES", 11)
    examples = [
        ("기계", "5 machines · 5 min · 5 items", "직관 100분", "정답 5분"),
        ("수련잎", "매일 2배 · 48일에 호수 전체", "직관 24일", "정답 47일"),
        ("달리기", "2등 선수를 추월", "직관 1등", "정답 2등"),
    ]
    for i, (name, prompt, trap, answer) in enumerate(examples):
        x = 0.7 + i * 4.22
        rect(s, x, 1.95, 3.8, 4.35, fill=WHITE, line=LINE)
        chip(s, name, x + 0.25, 2.2, 0.95, fill=BLUE_BG, color=BLUE)
        text(s, prompt, x + 0.35, 2.95, 3.1, 0.85, size=17, bold=True, align=PP_ALIGN.CENTER)
        rect(s, x + 0.35, 4.15, 3.1, 0.62, fill=RED_BG, line=RED_BG)
        text(s, trap, x + 0.48, 4.27, 2.84, 0.34, size=16, color=RED, bold=True, align=PP_ALIGN.CENTER)
        rect(s, x + 0.35, 5.0, 3.1, 0.62, fill=GREEN_BG, line=GREEN_BG)
        text(s, answer, x + 0.48, 5.12, 2.84, 0.34, size=16, color=GREEN, bold=True, align=PP_ALIGN.CENTER)
    text(s, "공통 trap 방향인가?    문제별 암기인가?    계산 일반 능력인가?", 1.2, 6.62, 10.95, 0.32, size=17, color=PURPLE, bold=True, align=PP_ALIGN.CENTER)
    footer(s, 11, "다양한 lure family가 필요한 이유")
    add_notes(s, "여러 유형을 써야 공통적인 직관 함정 방향과 문제별 계산 흔적을 구분할 수 있습니다.")

    # 12 — Trap vs clean
    s = new_slide()
    add_title(s, "Trap과 clean의 차이가 생기는 위치를 찾는다", "EXPERIMENT", 12)
    chip(s, "같은 계산", 0.85, 2.05, 1.3, fill=GRAY_BG, color=MUTED)
    rect(s, 0.85, 2.65, 3.1, 2.55, fill=RED_BG, line=RED)
    text(s, "TRAP", 1.2, 2.95, 2.4, 0.4, size=18, color=RED, bold=True, align=PP_ALIGN.CENTER)
    text(s, "직관 답 강조", 1.2, 3.67, 2.4, 0.42, size=23, color=NAVY, bold=True, align=PP_ALIGN.CENTER)
    rect(s, 4.45, 2.65, 3.1, 2.55, fill=GREEN_BG, line=GREEN)
    text(s, "CLEAN", 4.8, 2.95, 2.4, 0.4, size=18, color=GREEN, bold=True, align=PP_ALIGN.CENTER)
    text(s, "함정 제거", 4.8, 3.67, 2.4, 0.42, size=23, color=NAVY, bold=True, align=PP_ALIGN.CENTER)
    arrow(s, 7.65, 3.92, 8.35, 3.92)
    rect(s, 8.45, 2.35, 3.95, 3.15, fill=PURPLE_BG, line=PURPLE)
    text(s, "J-Lens map", 8.85, 2.72, 3.15, 0.42, size=22, color=PURPLE, bold=True, align=PP_ALIGN.CENTER)
    text(s, "layer × token", 8.85, 3.42, 3.15, 0.35, size=15, color=MUTED, align=PP_ALIGN.CENTER)
    text(s, "trap 단어 rank\n정답 단어 rank", 8.85, 4.0, 3.15, 0.75, size=17, color=NAVY, bold=True, align=PP_ALIGN.CENTER)
    rect(s, 2.4, 5.95, 8.5, 0.72, fill=BLUE_BG, line=BLUE_BG)
    text(s, "목표: 두 조건이 처음 갈라지는 layer × token", 2.7, 6.13, 7.9, 0.34, size=19, color=BLUE, bold=True, align=PP_ALIGN.CENTER)
    footer(s, 12)
    add_notes(s, "문제 난이도와 계산은 유지하고 함정 표현만 바꿔, 단어 방향이 처음 갈라지는 위치를 찾습니다.")

    # 13 — Tool roles
    s = new_slide()
    add_title(s, "읽기 → 분해 → 원인 검증", "J-LENS + SAE + INTERVENTION", 13)
    roles = [
        ("J-Lens", "어디서?", "어떤 단어 방향?", PURPLE_BG, PURPLE),
        ("SAE", "무슨 feature?", "activation 분해", BLUE_BG, BLUE),
        ("Patching / Steering", "실제 원인?", "답이 움직이나?", GREEN_BG, GREEN),
    ]
    for i, (name, q, desc, fill, color) in enumerate(roles):
        x = 0.75 + i * 4.2
        rect(s, x, 2.0, 3.75, 3.75, fill=fill, line=color)
        text(s, name, x + 0.25, 2.42, 3.25, 0.5, size=23, color=color, bold=True, align=PP_ALIGN.CENTER)
        text(s, q, x + 0.3, 3.35, 3.15, 0.52, size=25, color=NAVY, bold=True, align=PP_ALIGN.CENTER)
        text(s, desc, x + 0.3, 4.45, 3.15, 0.38, size=16, color=MUTED, align=PP_ALIGN.CENTER)
        if i < 2:
            arrow(s, x + 3.77, 3.82, x + 4.08, 3.82, color=LINE, width=3)
    text(s, "J-Lens만으로 인과관계를 주장하지 않는다", 2.55, 6.25, 8.2, 0.4, size=19, color=RED, bold=True, align=PP_ALIGN.CENTER)
    footer(s, 13)
    add_notes(s, "J-Lens는 후보 위치를 좁히는 readout입니다. 원인 주장은 반드시 patching이나 steering으로 확인합니다.")

    # 14 — Success criteria
    s = new_slide()
    add_title(s, "우리가 원하는 최종 패턴", "SUCCESS CRITERIA", 14)
    rows = [
        ("No reasoning", "함정답", "10¢", RED_BG, RED),
        ("Reasoning", "정답 + 긴 출력", "... therefore 5¢", BLUE_BG, BLUE),
        ("Trap steering", "정답 + 짧은 출력", "5¢", GREEN_BG, GREEN),
        ("Other benchmarks", "성능 유지·향상", "generalize", PURPLE_BG, PURPLE),
    ]
    for i, (condition, outcome, example, fill, color) in enumerate(rows):
        y = 1.9 + i * 1.13
        rect(s, 0.9, y, 11.55, 0.84, fill=fill, line=fill)
        text(s, condition, 1.2, y + 0.18, 2.45, 0.38, size=17, color=color, bold=True)
        text(s, outcome, 4.15, y + 0.18, 3.8, 0.38, size=18, color=NAVY, bold=True)
        text(s, example, 8.6, y + 0.18, 3.25, 0.38, size=16, color=color, font=FONT_MONO, align=PP_ALIGN.RIGHT)
    text(s, "정답률만 X    ·    출력 길이 + 전이 성능 + 인과 효과 함께", 1.75, 6.55, 9.85, 0.35, size=18, color=BLUE, bold=True, align=PP_ALIGN.CENTER)
    footer(s, 14)
    add_notes(s, "성공은 CRT 정답률 하나가 아니라 reasoning 토큰 감소, 다른 벤치마크 전이, 인과 효과까지 함께 보여야 합니다.")

    # 15 — Minimal experiment output
    s = new_slide()
    add_title(s, "결과 표는 네 줄이면 된다", "MINIMUM OUTPUT", 15)
    items = [
        ("1", "조건", "trap / clean", BLUE),
        ("2", "위치", "layer × token", PURPLE),
        ("3", "단어", "top-k + score", ORANGE),
        ("4", "개입", "정답률 + 길이", GREEN),
    ]
    for i, (num, head, value, color) in enumerate(items):
        x = 0.75 + i * 3.12
        rect(s, x, 2.2, 2.75, 3.4, fill=WHITE, line=color)
        text(s, num, x + 0.2, 2.48, 0.55, 0.55, size=28, color=color, bold=True, align=PP_ALIGN.CENTER)
        text(s, head, x + 0.3, 3.25, 2.15, 0.45, size=22, color=NAVY, bold=True, align=PP_ALIGN.CENTER)
        text(s, value, x + 0.25, 4.18, 2.25, 0.42, size=17, color=MUTED, font=FONT_MONO, align=PP_ALIGN.CENTER)
    rect(s, 2.3, 6.05, 8.75, 0.65, fill=BLUE_BG, line=BLUE_BG)
    text(s, "그림: layer × token heatmap    표: intervention effect", 2.55, 6.2, 8.25, 0.32, size=17, color=BLUE, bold=True, align=PP_ALIGN.CENTER)
    footer(s, 15)
    add_notes(s, "발표에서는 heatmap 한 장과 intervention 표 한 장이면 핵심 결과를 전달할 수 있습니다.")

    # 16 — Takeaway
    s = new_slide()
    add_title(s, "세 문장만 기억하면 된다", "TAKEAWAY", 16)
    takeaways = [
        ("1", "J-Lens", "중간 상태를 단어 방향으로 읽는다", PURPLE_BG, PURPLE),
        ("2", "CRT", "함정답과 정답이 갈라지는 위치를 찾는다", RED_BG, RED),
        ("3", "인과 검증", "SAE + steering으로 실제 원인을 확인한다", GREEN_BG, GREEN),
    ]
    for i, (num, head, desc, fill, color) in enumerate(takeaways):
        y = 1.85 + i * 1.48
        rect(s, 0.95, y, 11.4, 1.05, fill=fill, line=fill)
        text(s, num, 1.25, y + 0.22, 0.55, 0.5, size=25, color=color, bold=True, align=PP_ALIGN.CENTER)
        text(s, head, 2.05, y + 0.22, 2.25, 0.5, size=22, color=color, bold=True)
        text(s, desc, 4.25, y + 0.22, 7.45, 0.5, size=20, color=NAVY, bold=True)
    text(s, "다음: 실제 CRT J-Lens map 생성", 3.15, 6.42, 7.0, 0.42, size=21, color=BLUE, bold=True, align=PP_ALIGN.CENTER)
    footer(s, 16)
    add_notes(s, "마지막으로 J-Lens는 위치를 찾고, SAE는 구조를 찾고, 개입은 원인을 검증한다는 역할 구분을 강조합니다.")

    # 17 — Appendix official examples
    s = new_slide()
    add_title(s, "원 논문의 실제 사례 모음", "APPENDIX · OFFICIAL FIGURE", 17)
    rect(s, 0.7, 1.65, 11.95, 4.95, fill=WHITE, line=LINE)
    add_picture_contain(s, FIG_EXAMPLES, 0.85, 1.8, 11.65, 4.65)
    footer(s, 17, "Gurnee et al. (2026), Figure 3 · arXiv:2607.15495")
    add_notes(s, "질문이 들어오면 원 논문의 전체 사례를 보여주는 보조 슬라이드입니다.")

    # 18 — Appendix official method
    s = new_slide()
    add_title(s, "원 논문의 J-Lens 전체 구조", "APPENDIX · OFFICIAL FIGURE", 18)
    rect(s, 0.7, 1.65, 11.95, 4.95, fill=WHITE, line=LINE)
    add_picture_contain(s, FIG_METHOD, 0.85, 1.8, 11.65, 4.65)
    footer(s, 18, "Gurnee et al. (2026), Figure 4 · arXiv:2607.15495")
    add_notes(s, "세부 수식 질문이 들어오면 계산, 읽기, 개입의 세 구역을 짚어 설명합니다.")

    # Metadata and final save.
    prs.core_properties.title = "J-Lens: 모델은 언제 답을 알게 되는가?"
    prs.core_properties.subject = "Example-first explanation and CRT research plan"
    prs.core_properties.author = "MindScopeX"
    prs.core_properties.keywords = "J-Lens, Jacobian Lens, CRT, SAE, interpretability"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    return OUT, len(slides)


if __name__ == "__main__":
    output, count = make_deck()
    print(f"created={output}")
    print(f"slides={count}")
