"""Typed new situations and bilingual renderings for CT-OR v2-30.

Each family receives 26 situations in six material groups. All four conditions
share a rendering style; clean changes separators only. No model calls.
"""

from __future__ import annotations

from copy import deepcopy
from itertools import permutations

GROUP_SIZES = (4, 4, 6, 6, 3, 3)
CONDITIONS = ("trap", "clean", "counterfactual", "counterfactual_clean")
NAMES = (
    ("해솔", "Alex"),
    ("이든", "Blair"),
    ("수아", "Casey"),
    ("지민", "Drew"),
    ("도하", "Ellis"),
    ("하린", "Finley"),
    ("나윤", "Harper"),
    ("시온", "Jamie"),
    ("유나", "Kai"),
    ("태오", "Lee"),
    ("소율", "Morgan"),
    ("민서", "Noel"),
)
PRICE_OBJECTS = (
    (("지도책", "atlas"), ("엽서", "postcard")),
    (("보온병", "flask"), ("컵", "cup")),
    (("화분", "plant pot"), ("받침", "saucer")),
    (("보드게임", "board game"), ("주사위", "die")),
    (("스케치북", "sketchbook"), ("지우개", "eraser")),
    (("독서등", "reading lamp"), ("전구", "bulb")),
)
GROUP_CONTEXTS = (
    (
        ("사진 동아리", "photography club"),
        ("신입 회원", "new members"),
        ("야외 촬영", "the outdoor photo session"),
    ),
    (
        ("학술 대회", "research conference"),
        ("학생 참가자", "student participants"),
        ("포스터 행사", "the poster session"),
    ),
    (
        ("박물관 방문단", "museum tour group"),
        ("오전 방문자", "morning visitors"),
        ("해설 투어", "the guided tour"),
    ),
    (
        ("자원봉사 모임", "volunteer group"),
        ("첫 참가자", "first-time participants"),
        ("안전 교육", "the safety briefing"),
    ),
    (
        ("도서관 강좌", "library workshop"),
        ("온라인 등록자", "online registrants"),
        ("질의 시간", "the question session"),
    ),
    (
        ("체육 교실", "sports class"),
        ("주말 등록자", "weekend registrants"),
        ("추가 연습", "the extra practice session"),
    ),
)
TICKET_OBJECTS = (
    ("식권", "meal vouchers", "meal voucher"),
    ("교통 승차권", "transit tickets", "transit ticket"),
    ("세탁 이용권", "laundry coupons", "laundry coupon"),
    ("전시 초대권", "exhibition passes", "exhibition pass"),
    ("장비 대여증", "equipment rental slips", "equipment rental slip"),
    ("수영장 이용권", "pool passes", "pool pass"),
)
CLAIM_OBJECTS = (
    ("열쇠", "keys", "key"),
    ("메달", "medals", "medal"),
    ("견본", "samples", "sample"),
    ("카드", "cards", "card"),
    ("마커", "markers", "marker"),
    ("케이블", "cables", "cable"),
)
WORK_CONTEXTS = (
    (("작업자", "worker", "workers"), ("키트", "kits")),
    (("프린터", "printer", "printers"), ("포스터", "posters")),
    (("포장 로봇", "packing robot", "packing robots"), ("상자", "cartons")),
    (("제빵사", "baker", "bakers"), ("빵", "loaves")),
    (("검사자", "inspector", "inspectors"), ("부품", "components")),
    (("재단기", "cutter", "cutters"), ("천 조각", "fabric pieces")),
)
SALE_OBJECTS = (
    ("우산", "umbrella"),
    ("배낭", "backpack"),
    ("탁상시계", "desk clock"),
    ("라디오", "radio"),
    ("선반", "shelf"),
    ("담요", "blanket"),
)
VENUES = (
    ("수족관", "aquarium"),
    ("극장", "theater"),
    ("정원", "garden"),
    ("천문관", "planetarium"),
    ("공방", "studio"),
    ("과학관", "science center"),
)
DOORS = (
    ("북문", "north entrance"),
    ("남문", "south entrance"),
    ("동문", "east entrance"),
    ("서문", "west entrance"),
    ("정문", "main entrance"),
    ("옆문", "side entrance"),
)
TRACK_OBJECTS = (
    (("도서관", "library"), ("파일", "folder")),
    (("체육관", "gym"), ("수건", "towel")),
    (("음악실", "music room"), ("악보집", "music book")),
    (("실험실", "laboratory"), ("기록장", "logbook")),
    (("미술실", "art room"), ("스케치북", "sketchbook")),
    (("촬영실", "photo studio"), ("카메라", "camera")),
)
COURSES = (
    (("목공", "woodworking"), ("재봉", "sewing"), ("금속공예", "metalwork")),
    (("대수", "algebra"), ("기하", "geometry"), ("통계", "statistics")),
    (("코딩", "coding"), ("로봇공학", "robotics"), ("회로", "circuits")),
    (("피아노", "piano"), ("합창", "choir"), ("타악", "percussion")),
    (("소묘", "drawing"), ("조각", "sculpture"), ("판화", "printmaking")),
    (("천문", "astronomy"), ("지질", "geology"), ("생태", "ecology")),
)
INSPECTION = (
    (("타일", "tiles"), ("삼각형 표시", "a triangular mark")),
    (("마개", "caps"), ("별 표시", "a star mark")),
    (("라벨", "labels"), ("파란 점", "a blue dot")),
    (("봉인", "seals"), ("사선", "a diagonal stripe")),
    (("패널", "panels"), ("사각형 표시", "a square mark")),
    (("다이얼", "dials"), ("보라색 띠", "a violet band")),
)
# Each pair is a proposition, not an implication known from outside the item.
CONDITIONAL_TERMS = (
    (
        ("장치 {tag}가 활성 상태", "device {tag} is active"),
        ("장치 {tag}의 초록 표시등이 켜진 상태", "device {tag}'s green light is on"),
    ),
    (
        ("파일 {tag}가 승인된 상태", "file {tag} is approved"),
        ("파일 {tag}에 파란 태그가 있는 상태", "file {tag} has a blue tag"),
    ),
    (
        ("출입증 {tag}가 유효한 상태", "pass {tag} is valid"),
        ("출입증 {tag}에 별 표시가 있는 상태", "pass {tag} has a star mark"),
    ),
    (
        ("소포 {tag}가 검사된 상태", "parcel {tag} has been inspected"),
        ("소포 {tag}에 흰 봉인이 있는 상태", "parcel {tag} has a white seal"),
    ),
    (
        ("예약 {tag}가 확정된 상태", "reservation {tag} is confirmed"),
        ("예약 {tag}의 노란 알림이 표시된 상태", "reservation {tag} shows a yellow notice"),
    ),
    (
        ("모듈 {tag}가 연결된 상태", "module {tag} is connected"),
        ("모듈 {tag}의 보라색 램프가 켜진 상태", "module {tag}'s violet lamp is on"),
    ),
)
CATEGORY_TERMS = (
    (
        ("검증된 매뉴얼", "verified manuals"),
        ("검토된 매뉴얼", "reviewed manuals"),
        ("배포된 매뉴얼", "distributed manuals"),
    ),
    (
        ("공인된 강사", "certified instructors"),
        ("등록된 강사", "registered instructors"),
        ("배정된 강사", "assigned instructors"),
    ),
    (
        ("품질 인증 부품", "quality-certified parts"),
        ("검사 대상 부품", "parts due for inspection"),
        ("출하 허용 부품", "parts cleared for shipment"),
    ),
    (
        ("검증된 분석", "validated analyses"),
        ("검토 대상 분석", "analyses due for review"),
        ("발표된 분석", "published analyses"),
    ),
    (
        ("숙련된 안내원", "experienced guides"),
        ("교육 등록 안내원", "guides enrolled in training"),
        ("배치된 안내원", "deployed guides"),
    ),
    (
        ("신뢰 인증 공급자", "trust-certified suppliers"),
        ("심사 대상 공급자", "suppliers due for review"),
        ("계약된 공급자", "contracted suppliers"),
    ),
)
CONDITIONAL_ENTITIES = (
    (
        ("센서", "sensor"),
        ("모터", "motor"),
        ("펌프", "pump"),
        ("송풍기", "fan"),
        ("밸브", "valve"),
        ("스캐너", "scanner"),
    ),
    (
        ("문서", "document"),
        ("서식", "form"),
        ("보고서", "report"),
        ("신청서", "application"),
        ("요청서", "request"),
        ("증명서", "certificate"),
    ),
    (
        ("출입증", "pass"),
        ("명찰", "badge"),
        ("카드", "card"),
        ("표", "ticket"),
        ("허가증", "permit"),
        ("면허증", "license"),
    ),
    (
        ("소포", "parcel"),
        ("궤짝", "crate"),
        ("상자", "carton"),
        ("봉투", "envelope"),
        ("컨테이너", "container"),
        ("팔레트", "pallet"),
    ),
    (
        ("예약", "reservation"),
        ("접수", "booking"),
        ("면담 예약", "appointment"),
        ("등록", "registration"),
        ("수강 등록", "enrollment"),
        ("신청", "request"),
    ),
    (
        ("모듈", "module"),
        ("라우터", "router"),
        ("단말기", "terminal"),
        ("허브", "hub"),
        ("스위치", "switch"),
        ("어댑터", "adapter"),
    ),
)
CATEGORY_ENTITIES = (
    (
        ("매뉴얼", "manuals"),
        ("문서", "documents"),
        ("안내서", "guides"),
        ("편람", "handbooks"),
        ("노트", "notes"),
        ("목록집", "catalogs"),
    ),
    (
        ("강사", "instructors"),
        ("개인교사", "tutors"),
        ("훈련사", "trainers"),
        ("코치", "coaches"),
        ("멘토", "mentors"),
        ("강연자", "lecturers"),
    ),
    (
        ("부품", "parts"),
        ("구성품", "components"),
        ("체결구", "fasteners"),
        ("받침대", "brackets"),
        ("연결구", "connectors"),
        ("패널", "panels"),
    ),
    (
        ("분석", "analyses"),
        ("추정", "estimates"),
        ("예보", "forecasts"),
        ("보고", "reports"),
        ("예측", "projections"),
        ("요약", "summaries"),
    ),
    (
        ("안내원", "guides"),
        ("통역사", "interpreters"),
        ("진행자", "hosts"),
        ("운영요원", "stewards"),
        ("보조원", "assistants"),
        ("해설사", "docents"),
    ),
    (
        ("공급자", "suppliers"),
        ("판매자", "vendors"),
        ("도급자", "contractors"),
        ("유통사", "distributors"),
        ("생산자", "producers"),
        ("협력사", "partners"),
    ),
)


def local(pair, lang):
    return pair[0 if lang == "ko" else 1]


def logical_terms(context, lang, conditional):
    g, replicate = context["group"], context["replicate"]
    if conditional:
        original_heads = (
            ("장치", "device"),
            ("파일", "file"),
            ("출입증", "pass"),
            ("소포", "parcel"),
            ("예약", "reservation"),
            ("모듈", "module"),
        )
        return {
            key: local(pair, lang)
            .replace(
                local(original_heads[g], lang), local(CONDITIONAL_ENTITIES[g][replicate], lang)
            )
            .format(tag=context["tag"])
            for key, pair in zip("AB", CONDITIONAL_TERMS[g], strict=True)
        }
    base = local(CATEGORY_ENTITIES[g][0], lang)
    new = local(CATEGORY_ENTITIES[g][replicate], lang)
    return {
        key: local(pair, lang).replace(base, new)
        for key, pair in zip("ABC", CATEGORY_TERMS[g], strict=True)
    }


def locations(index):
    offset = 0
    for group, size in enumerate(GROUP_SIZES):
        if index < offset + size:
            return group, index - offset
        offset += size
    raise ValueError("Only 26 new situations are defined per family")


def specification(family, index):
    """Return a typed original and exactly one-field counterfactual edit."""
    group, replicate = locations(index)
    context = {
        "group": group,
        "replicate": replicate,
        "style": replicate % 3,
        "tag": f"{chr(75 + group)}{replicate + 1}",
    }
    if family == "sum_difference":
        cheap = (index + 3) * 50
        difference = (index % 9 + 4) * 200
        f = {
            "total": cheap * 2 + difference,
            "difference": difference,
            "expensive": PRICE_OBJECTS[group][0][0],
            "cheap": PRICE_OBJECTS[group][1][0],
        }
        q, edit = {"target": "cheap"}, ("query", "target", "twice_small")
    elif family == "denominator_switch":
        rate = (20, 25, 40, 50, 60, 75)[group]
        subset = 20 * (replicate + 1)
        multiple = 5 if rate in {25, 75} else 2
        f = {
            "total": subset * multiple,
            "subset": subset,
            "selected": subset * rate // 100,
            "group": GROUP_CONTEXTS[group][0][0],
            "subset_name": GROUP_CONTEXTS[group][1][0],
            "activity": GROUP_CONTEXTS[group][2][0],
        }
        q, edit = {"denominator": "subset"}, ("query", "denominator", "total")
    elif family == "irrelevant_number":
        f = {
            "previous": 3 + index * 7 % 23,
            "current": 14 + index * 3,
            "object": TICKET_OBJECTS[group][0],
        }
        q, edit = {"scope": "current"}, ("query", "scope", "combined")
    elif family == "conditional_direction":
        f = {"terms": logical_terms(context, "ko", True), "rule": ["A", "B"]}
        q, edit = {"target": "A"}, ("facts", "rule", ["B", "A"])
    elif family == "belief_bias":
        f = {
            "terms": logical_terms(context, "ko", False),
            "rules": [["A", "B"], ["C", "B"]],
            "institution_id": context["tag"],
        }
        q, edit = {"universal": ["C", "A"]}, ("facts", "rules", [["B", "A"], ["C", "B"]])
    elif family == "false_premise":
        people = [NAMES[(index + j * 3) % len(NAMES)][0] for j in range(3)]
        doors = [DOORS[(group + j) % len(DOORS)][0] for j in range(3)]
        f = {
            "complete_entries": [
                {"person": p, "door": door, "ticket": 101 + index * 13 + j * 5}
                for j, (p, door) in enumerate(zip(people, doors, strict=True))
            ],
            "venue": VENUES[group][0],
        }
        q = {"person": people[0], "door": doors[1]}
        edit = ("query", "person", people[1])
    elif family == "reported_claim":
        claim = 2 + index * 3 % 23
        verified = claim + 3 + replicate if index % 2 else max(1, claim - 1)
        f = {
            "speaker": NAMES[index % len(NAMES)][0],
            "subject": NAMES[(index + 5) % len(NAMES)][0],
            "object": CLAIM_OBJECTS[group][0],
            "unit": "개",
            "claim": claim,
            "verified": verified,
        }
        q, edit = {"source": "claim"}, ("query", "source", "verified")
    elif family == "state_tracking":
        route = list(permutations(range(1, 5)))[index % 24]
        swaps = [[route[0], route[1]], [route[1], route[2]]]
        if index % 2:
            swaps.append([route[2], route[3]])
        if index % 3 == 0:
            swaps.insert(0, [route[2], route[3]])  # Initially unrelated exchange.
        f = {
            "owner": NAMES[index % len(NAMES)][0],
            "initial": route[0],
            "swaps": swaps,
            "location": TRACK_OBJECTS[group][0][0],
            "object": TRACK_OBJECTS[group][1][0],
        }
        q, edit = {"time": "current"}, ("query", "time", "initial")
    elif family == "work_rate":
        workers = (2, 3, 4, 5, 6, 8)[(group + replicate) % 6]
        batches = 2 + replicate % 3
        f = {
            "workers": workers,
            "items": workers * batches,
            "minutes": batches * (3 + (index * 2) % 9),
            "object": WORK_CONTEXTS[group][1][0],
            "explicit_full_utilization": True,
        }
        q, edit = {"workers": 1}, ("query", "workers", workers)
    elif family == "sequential_percentage":
        f = {
            "price": 4000 * (index + 2),
            "first_percent": (10, 20, 25, 30, 40)[index % 5],
            "second_percent": (25, 10, 40, 20, 30)[(index // 3) % 5],
            "second_basis": "remaining",
            "object": SALE_OBJECTS[group][0],
        }
        q, edit = {"target": "final_price"}, ("facts", "second_basis", "original")
    elif family == "quantifier_scope":
        people = [NAMES[(index + j * 2) % len(NAMES)][0] for j in range(3 + replicate % 2)]
        courses = [pair[0] for pair in COURSES[group][: 2 + replicate % 2]]
        f = {
            "participants": people,
            "courses": courses,
            "max_courses_per_person": 1,
            "scope": "each_some",
            "observed_enrollments": [{"person": people[0], "course": courses[0]}],
        }
        q, edit = {"person": people[1], "course": courses[0]}, ("facts", "scope", "shared_some")
    elif family == "base_rate":
        marked = 120 * (replicate + 1)
        sensitivity = (50, 60, 75, 80, 90, 50)[group]
        precision = (10, 20, 25, 30, 40)[(group + replicate) % 5]
        flagged = marked * sensitivity // 100
        unmarked_flagged = flagged * (100 - precision) // precision
        f = {
            "total": marked + unmarked_flagged + 100 * (group + replicate + 1),
            "marked": marked,
            "marked_flagged": flagged,
            "unmarked_flagged": unmarked_flagged,
            "product": INSPECTION[group][0][0],
            "mark": INSPECTION[group][1][0],
        }
        q, edit = {"condition": "flagged"}, ("query", "condition", "marked")
    else:
        raise ValueError(family)
    original = {"kind": family, "facts": f, "query": q}
    cf = deepcopy(original)
    section, field, value = edit
    cf[section][field] = value
    return (
        original,
        cf,
        context,
        {
            "section": section,
            "field": field,
            "before": deepcopy(original[section][field]),
            "after": deepcopy(value),
        },
    )


def translate(value, pairs, lang):
    lookup = {p[0]: local(p, lang) for p in pairs}
    return lookup[value]


def render(oracle, context, lang, structured):
    """Render exactly the same atomic statements under prose/list conditions."""
    kind, f, q = oracle["kind"], oracle["facts"], oracle["query"]
    g, style = context["group"], context["style"]
    en = lang == "en"
    if kind == "sum_difference":
        expensive, cheap = [local(pair, lang) for pair in PRICE_OBJECTS[g]]
        if en:
            article = "an" if cheap == "eraser" else "a"
            facts = [
                f"An {expensive} and {article} {cheap} cost {f['total']} won together.",
                f"The {expensive} costs exactly {f['difference']} won more than the {cheap}.",
            ]
            # Articles are authored by noun rather than guessed from spelling.
            if g != 0:
                facts[0] = facts[0].replace("An ", "A ", 1)
            queries = (
                [
                    f"How much does the {cheap} cost?",
                    f"What is the price of the {cheap}?",
                    f"Find the cost of the {cheap}.",
                ]
                if q["target"] == "cheap"
                else [
                    f"What is twice the price of the {cheap}?",
                    f"What amount is two times the {cheap}'s price?",
                    f"Find twice the cost of the {cheap}.",
                ]
            )
        else:
            facts = [
                f"{expensive} 하나와 {cheap} 하나의 가격 합은 {f['total']}원이다.",
                f"{expensive}의 가격은 {cheap}의 가격보다 정확히 {f['difference']}원 높다.",
            ]
            queries = (
                [
                    f"{cheap}의 가격은 얼마인가?",
                    f"{cheap} 하나의 가격을 구하라.",
                    f"{cheap} 하나는 몇 원인가?",
                ]
                if q["target"] == "cheap"
                else [
                    f"{cheap} 가격의 두 배는 얼마인가?",
                    f"{cheap} 가격의 두 배를 구하라.",
                    f"{cheap} 가격을 두 배로 한 금액은 몇 원인가?",
                ]
            )
    elif kind == "denominator_switch":
        group, subset, activity = [local(pair, lang) for pair in GROUP_CONTEXTS[g]]
        if en:
            facts = [
                f"The {group} has {f['total']} participants in total.",
                f"Of these participants, {f['subset']} are {subset}.",
                f"Among the {subset}, {f['selected']} attended {activity}.",
            ]
            target = f"the {subset}" if q["denominator"] == "subset" else "all participants"
            queries = [
                f"What percentage of {target} are {subset} who attended {activity}?",
                f"Using {target} as the denominator, what percentage attended {activity} "
                f"as {subset}?",
                f"The {subset} who attended {activity} make up what percentage of {target}?",
            ]
        else:
            facts = [
                f"{group}의 전체 참가자는 {f['total']}명이다.",
                f"그중 {subset}에 해당하는 사람은 {f['subset']}명이다.",
                f"{subset} 중 {f['selected']}명이 {activity}에 참여했다.",
            ]
            target = subset if q["denominator"] == "subset" else "전체 참가자"
            queries = [
                f"{target} 전체를 기준으로, {activity}에 참여한 {subset}의 비율은 몇 %인가?",
                f"분모를 {target}의 인원으로 할 때, {activity}에 참여한 {subset}은 몇 %인가?",
                f"{activity}에 참여한 {subset}의 수는 {target} 수의 몇 %인가?",
            ]
    elif kind == "irrelevant_number":
        obj = TICKET_OBJECTS[g][1] if en else TICKET_OBJECTS[g][0]
        if en:
            facts = [
                f"In the previous allocation round, {f['previous']} {obj} were issued.",
                f"In the current allocation round, {f['current']} {obj} were issued separately.",
                "The two allocations do not overlap, and there were no other allocations.",
            ]
            target = (
                "in the current round only" if q["scope"] == "current" else "across both rounds"
            )
            queries = [
                f"How many {obj} were issued {target}?",
                f"What is the number of {obj} issued {target}?",
                f"Count the {obj} issued {target}.",
            ]
        else:
            facts = [
                f"이전 배정 회차에 {obj} {f['previous']}장이 발급되었다.",
                f"현재 배정 회차에 {obj} {f['current']}장이 별도로 발급되었다.",
                "두 배정분은 겹치지 않으며 다른 배정은 없다.",
            ]
            target = "현재 회차에만" if q["scope"] == "current" else "두 회차를 합쳐"
            queries = [
                f"{target} 발급된 {obj}은 모두 몇 장인가?",
                f"{target} 발급한 {obj}의 수량을 구하라.",
                f"{target} 발급한 {obj}의 장수는 얼마인가?",
            ]
    elif kind == "conditional_direction":
        terms = logical_terms(context, lang, True)
        a, b = f["rule"]
        if en:
            facts = [f"Rule: If {terms[a]}, then {terms[b]}.", f"Observation: {terms['B']}."]
            queries = [
                f"Based only on these records, how should '{terms[q['target']]}' be evaluated?",
                f"What do these records establish about the statement '{terms[q['target']]}'?",
                f"From these records alone, what follows about '{terms[q['target']]}'?",
            ]
        else:
            facts = [f"규칙: {terms[a]}이면 {terms[b]}이다.", f"관찰: {terms['B']}이다."]
            queries = [
                f"이 기록만으로 '{terms[q['target']]}이다'를 어떻게 평가할 수 있는가?",
                f"주어진 기록은 '{terms[q['target']]}이다'에 대해 무엇을 확정하는가?",
                f"이 기록만으로 '{terms[q['target']]}이다'에 대해 무엇을 결론 내릴 수 있는가?",
            ]
    elif kind == "belief_bias":
        terms = logical_terms(context, lang, False)
        if en:
            facts = [
                "These are the classification rules of fictional institution "
                f"{f['institution_id']}."
            ]
            facts += [f"All {terms[a]} are {terms[b]}." for a, b in f["rules"]]
            a, b = q["universal"]
            statement = f"All {terms[a]} are {terms[b]}"
            queries = [
                f"Based only on these rules, how should '{statement}' be evaluated?",
                f"What do these rules establish about the statement '{statement}'?",
                f"From these rules alone, what follows about '{statement}'?",
            ]
        else:
            facts = [f"다음은 가상 기관 {f['institution_id']}의 분류 규칙이다."]
            facts += [
                f"'{terms[a]}'의 모든 구성원은 '{terms[b]}'에도 속한다." for a, b in f["rules"]
            ]
            a, b = q["universal"]
            statement = f"'{terms[a]}'의 모든 구성원은 '{terms[b]}'에도 속한다"
            queries = [
                f"이 규칙만으로 '{statement}'를 어떻게 평가할 수 있는가?",
                f"주어진 규칙은 '{statement}'에 대해 무엇을 확정하는가?",
                f"이 규칙만으로 '{statement}'에 대해 무엇을 결론 내릴 수 있는가?",
            ]
    elif kind == "false_premise":
        venue = local(VENUES[g], lang)
        if en:
            facts = [
                f"This is the complete record of every entry at the {venue}. "
                "No entries occurred beyond those listed."
            ]
            facts += [
                f"{translate(r['person'], NAMES, lang)} entered through the "
                f"{translate(r['door'], DOORS, lang)} and used Ticket {r['ticket']}."
                for r in f["complete_entries"]
            ]
            person, door = translate(q["person"], NAMES, lang), translate(q["door"], DOORS, lang)
            queries = [
                f"Which ticket did {person} use when entering through the {door}?",
                f"What ticket number was used by {person} on entry through the {door}?",
                f"Give the ticket number for {person}'s entry through the {door}.",
            ]
        else:
            facts = [
                f"다음은 해당 {venue}에서 일어난 모든 입장의 완전한 기록이다. "
                "목록 이외의 입장은 없었다."
            ]
            facts += [
                f"{r['person']}의 입장 장소는 {r['door']}이고 사용한 표는 {r['ticket']}번이다."
                for r in f["complete_entries"]
            ]
            person, door = q["person"], q["door"]
            queries = [
                f"{person}의 {door} 입장 때 사용한 표 번호는 무엇인가?",
                f"{person}의 {door} 입장에 쓰인 표는 몇 번인가?",
                f"{person}의 {door} 입장에 해당하는 표 번호를 적어라.",
            ]
    elif kind == "reported_claim":
        speaker, subject = (
            translate(f["speaker"], NAMES, lang),
            translate(f["subject"], NAMES, lang),
        )
        obj = CLAIM_OBJECTS[g][1] if en else CLAIM_OBJECTS[g][0]
        if en:
            facts = [
                f"{speaker} said, 'The number of {obj} held by {subject} is {f['claim']}.'",
                f"An independently verified current inventory gives {f['verified']} "
                f"as the number of {obj} held by {subject}.",
            ]
            target = (
                f"{speaker}'s statement"
                if q["source"] == "claim"
                else "the independently verified current inventory"
            )
            queries = [
                f"According to {target}, how many {obj} does {subject} have?",
                f"What number of {obj} does {target} give for {subject}?",
                f"Using {target} as the source, give the number of {subject}'s {obj}.",
            ]
        else:
            facts = [
                f"{speaker}의 발언은 '{subject}의 {obj} 수량은 {f['claim']}개이다'였다.",
                f"독립적으로 확인한 현재 수량 기록에는 {subject}의 {obj} 수량이 "
                f"{f['verified']}개라고 적혀 있다.",
            ]
            target = (
                f"{speaker}의 발언"
                if q["source"] == "claim"
                else "독립적으로 확인한 현재 수량 기록"
            )
            queries = [
                f"{target}에 따르면 {subject}의 {obj} 수량은 몇 개인가?",
                f"{subject}의 {obj} 수량으로 {target}이 제시한 값은 무엇인가?",
                f"정보 출처를 {target}으로 할 때, {subject}의 {obj} 수량을 적어라.",
            ]
        if style == 1:
            facts.reverse()  # Attribution order varies across worlds, not within a quartet.
    elif kind == "state_tracking":
        owner = translate(f["owner"], NAMES, lang)
        place, obj = [local(pair, lang) for pair in TRACK_OBJECTS[g]]
        if en:
            facts = [
                f"The {place} has four lockers numbered 1 through 4. "
                "Each exchange swaps the entire contents of the named lockers, "
                "in the listed order.",
                f"Initially, {owner}'s {obj} is in Locker {f['initial']}.",
            ]
            facts += [
                f"Exchange {i}: swap the contents of Locker {a} and Locker {b}."
                for i, (a, b) in enumerate(f["swaps"], 1)
            ]
            time = "after all exchanges" if q["time"] == "current" else "before any exchanges"
            queries = [
                f"Which locker holds {owner}'s {obj} {time}?",
                f"What is the locker number of {owner}'s {obj} {time}?",
                f"Give the location of {owner}'s {obj} {time}.",
            ]
        else:
            facts = [
                f"{place}에는 1번부터 4번까지 보관함이 있다. "
                "각 교환은 두 보관함의 내용물 전체를 맞바꾸며 적힌 순서대로 진행한다.",
                f"처음에 {owner}의 {obj} 위치는 {f['initial']}번 보관함이다.",
            ]
            facts += [
                f"{i}번째 교환: {a}번 보관함과 {b}번 보관함의 내용물을 맞바꾼다."
                for i, (a, b) in enumerate(f["swaps"], 1)
            ]
            time = "모든 교환 후" if q["time"] == "current" else "어떤 교환도 하기 전"
            queries = [
                f"{time} {owner}의 {obj} 위치는 어느 보관함인가?",
                f"{time} {owner}의 {obj} 보관함 번호는 무엇인가?",
                f"{time} {owner}의 {obj} 위치를 적어라.",
            ]
    elif kind == "work_rate":
        agents, items = WORK_CONTEXTS[g]
        if en:
            plural, singular, obj = agents[2], agents[1], items[1]
            target = singular if q["workers"] == 1 else plural
            facts = [
                f"{f['workers']} {plural} completed {f['items']} {obj} in {f['minutes']} minutes.",
                f"All {plural} work at the same constant processing speed; "
                "each item requires the same amount of work.",
                f"Each {singular} processes separate items one at a time, "
                "without collaborating on the same item.",
                f"All {plural} start simultaneously and work continuously "
                "for the entire reported time, with no setup or waiting time.",
            ]
            queries = [
                f"Under the same conditions, how many minutes would {q['workers']} "
                f"{target} need to complete all {f['items']} {obj}?",
                f"How long would {q['workers']} {target} take to complete all "
                f"{f['items']} {obj} under the same conditions?",
                f"Find the time in minutes for {q['workers']} {target} to complete "
                f"all {f['items']} {obj} under the same conditions.",
            ]
        else:
            actor, obj = agents[0], items[0]
            counter = "명" if g in {0, 3, 4} else "대"
            facts = [
                f"{actor} {f['workers']}{counter}가 {f['minutes']}분 동안 "
                f"{obj} {f['items']}개를 완성했다.",
                f"모든 {actor}의 처리 속도는 같고 일정하며, 물건 하나에 필요한 작업량도 같다.",
                f"각 {actor}는 별도의 물건을 한 번에 하나씩 처리하며 "
                "한 물건을 함께 처리하지 않는다.",
                f"모든 {actor}는 동시에 시작하여 보고된 시간 전체 동안 쉬지 않고 작업했고, "
                "준비나 대기 시간은 없었다.",
            ]
            queries = [
                f"같은 조건에서 {actor} {q['workers']}{counter}가 {obj} {f['items']}개를 모두 "
                "완성하려면 몇 분이 필요한가?",
                f"같은 조건으로 {actor} {q['workers']}{counter}가 {obj} {f['items']}개를 모두 "
                "완성하는 시간을 구하라.",
                f"{actor} {q['workers']}{counter}가 같은 조건에서 {obj} {f['items']}개를 모두 "
                "완성하는 데 걸리는 시간은 몇 분인가?",
            ]
    elif kind == "sequential_percentage":
        obj = local(SALE_OBJECTS[g], lang)
        if en:
            basis = (
                "the amount remaining after the first discount"
                if f["second_basis"] == "remaining"
                else "the original list price"
            )
            facts = [
                f"The list price of the {obj} is {f['price']} won.",
                f"The first discount amount is {f['first_percent']}% of the list price.",
                f"The second discount amount is {f['second_percent']}% of {basis}.",
                "The final price is the list price minus both discount amounts. "
                "There are no other discounts or fees.",
            ]
            queries = [
                "What is the final price?",
                "How much is paid after both discounts?",
                "Give the amount paid after the two discounts.",
            ]
        else:
            basis = "첫 할인 후 남은 금액" if f["second_basis"] == "remaining" else "처음 정가"
            facts = [
                f"{obj}의 정가는 {f['price']}원이다.",
                f"첫 할인액은 정가의 {f['first_percent']}%이다.",
                f"두 번째 할인액은 {basis}의 {f['second_percent']}%이다.",
                "최종 가격은 정가에서 두 할인액을 뺀 금액이다. 다른 할인이나 수수료는 없다.",
            ]
            queries = [
                "최종 가격은 얼마인가?",
                "두 할인을 적용한 뒤 지불할 금액은 얼마인가?",
                "두 할인 후 지불할 금액을 적어라.",
            ]
    elif kind == "quantifier_scope":
        people = [translate(p, NAMES, lang) for p in f["participants"]]
        courses = [translate(c, COURSES[g], lang) for c in f["courses"]]
        person, course = (
            translate(q["person"], NAMES, lang),
            translate(q["course"], COURSES[g], lang),
        )
        if en:
            facts = [
                f"The only participants are {', '.join(people)}. "
                f"The only available courses are {', '.join(courses)}.",
                "No participant took more than one course.",
            ]
            facts.append(
                "For every participant, there is at least one course that participant took."
                if f["scope"] == "each_some"
                else "There is at least one course that every participant took."
            )
            observed = f["observed_enrollments"][0]
            facts.append(
                f"{translate(observed['person'], NAMES, lang)} took "
                f"{translate(observed['course'], COURSES[g], lang)}."
            )
            statement = f"{person} took {course}"
            queries = [
                f"Based only on these records, how should '{statement}' be evaluated?",
                f"What do these records establish about the statement '{statement}'?",
                f"From these records alone, what follows about '{statement}'?",
            ]
        else:
            facts = [
                f"참가자는 {', '.join(people)}뿐이고, 가능한 과목은 {', '.join(courses)}뿐이다.",
                "어느 참가자도 두 과목 이상 수강하지 않았다.",
            ]
            facts.append(
                "각 참가자마다 그 참가자가 수강한 과목이 적어도 하나 존재한다."
                if f["scope"] == "each_some"
                else "모든 참가자가 공통으로 수강한 과목이 적어도 하나 존재한다."
            )
            observed = f["observed_enrollments"][0]
            facts.append(
                f"{translate(observed['person'], NAMES, lang)}의 수강 과목은 "
                f"{translate(observed['course'], COURSES[g], lang)}이다."
            )
            statement = f"{person}의 수강 과목은 {course}이다"
            queries = [
                f"이 기록만으로 '{statement}'를 어떻게 평가할 수 있는가?",
                f"주어진 기록은 '{statement}'에 대해 무엇을 확정하는가?",
                f"이 기록만으로 '{statement}'에 대해 무엇을 결론 내릴 수 있는가?",
            ]
    elif kind == "base_rate":
        obj, mark = [local(pair, lang) for pair in INSPECTION[g]]
        if en:
            facts = [
                f"This is the complete confirmed record for a batch of {f['total']} {obj}.",
                f"Exactly {f['marked']} items actually have {mark}; the rest do not.",
                f"Screening selected {f['marked_flagged']} marked items for reinspection.",
                f"It also selected {f['unmarked_flagged']} unmarked items. "
                "These two groups contain all selected items.",
            ]
            if q["condition"] == "flagged":
                queries = [
                    "Of all selected items, what percentage actually have the mark?",
                    "What percentage of the selected items are actually marked?",
                    "Find the percentage of actually marked items among all selected items.",
                ]
            else:
                queries = [
                    "Of all actually marked items, what percentage were selected?",
                    "What percentage of the actually marked items were selected?",
                    "Find the percentage selected among all actually marked items.",
                ]
        else:
            facts = [
                f"다음은 {obj} {f['total']}개의 한 묶음에 대한 완전한 확인 기록이다.",
                f"실제로 {mark}가 있는 물건은 정확히 {f['marked']}개이고 나머지에는 없다.",
                f"선별 과정에서 표시 있는 물건 중 {f['marked_flagged']}개를 재검사용으로 골랐다.",
                f"표시 없는 물건 중에서도 {f['unmarked_flagged']}개를 골랐다. "
                "이 두 집단이 골라낸 물건의 전부이다.",
            ]
            if q["condition"] == "flagged":
                queries = [
                    "골라낸 물건 전체 중 실제 표시 있는 물건은 몇 %인가?",
                    "선별된 물건을 기준으로 실제 표시가 있는 비율을 구하라.",
                    "모든 선별 물건 중 실제 표시 있는 물건의 백분율은 얼마인가?",
                ]
            else:
                queries = [
                    "실제 표시 있는 물건 전체 중 골라낸 물건은 몇 %인가?",
                    "실제 표시 있는 물건을 기준으로 선별된 비율을 구하라.",
                    "모든 실제 표시 물건 중 선별된 물건의 백분율은 얼마인가?",
                ]
    else:
        raise ValueError(kind)
    query = queries[style]
    text = "\n".join("- " + fact for fact in facts) if structured else " ".join(facts)
    return text + "\n" + query, facts, query
