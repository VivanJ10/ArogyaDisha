"""
ui_art.py — original flat SVG illustrations for the ArogyaDisha story pages.

Drawn by hand for this project (no stock photos, no scraped images, no AI),
so there are no licence or attribution issues. Pure strings: nothing here
touches the network or any model.
"""

from __future__ import annotations

BLUE = "#2563EB"
NAVY = "#0F3D6E"
SKY = "#DBEAFE"
CORAL = "#FF6B57"
SUN = "#FFB020"
GREEN = "#16A34A"
TEAL = "#0D9488"
MINT = "#CCFBF1"
INK = "#0F172A"
SKIN = ("#8D5524", "#C68642", "#A86B3C", "#E0AC69", "#6B3E1F")


def _person(x: float, y: float, skin: str, body: str, *, h: float = 1.0, sari: str | None = None,
            hair: str = "#1F2937", stick: bool = False, child: str | None = None, cap: str | None = None) -> str:
    """A simple standing person; (x, y) is where the feet touch the ground."""
    s = h
    head_r = 11 * s
    top = y - 92 * s
    parts = [
        # legs
        f'<rect x="{x - 9 * s:.1f}" y="{y - 34 * s:.1f}" width="7" height="{34 * s:.1f}" rx="3" fill="{INK}" opacity=".85"/>',
        f'<rect x="{x + 2 * s:.1f}" y="{y - 34 * s:.1f}" width="7" height="{34 * s:.1f}" rx="3" fill="{INK}" opacity=".85"/>',
        # body
        f'<rect x="{x - 15 * s:.1f}" y="{top + 2 * head_r:.1f}" width="{30 * s:.1f}" height="{44 * s:.1f}" rx="{12 * s:.1f}" fill="{body}"/>',
    ]
    if sari:  # sari drape: a diagonal band plus a longer skirt
        parts.append(f'<path d="M{x - 15 * s:.1f} {top + 2 * head_r + 4:.1f} L{x + 15 * s:.1f} {top + 2 * head_r + 30 * s:.1f} '
                     f'L{x + 15 * s:.1f} {top + 2 * head_r + 40 * s:.1f} L{x - 15 * s:.1f} {top + 2 * head_r + 14 * s:.1f}Z" fill="{sari}"/>')
        parts.append(f'<path d="M{x - 16 * s:.1f} {y - 40 * s:.1f} H{x + 16 * s:.1f} L{x + 19 * s:.1f} {y - 2:.1f} H{x - 19 * s:.1f}Z" fill="{body}"/>')
    parts += [
        f'<circle cx="{x:.1f}" cy="{top + head_r:.1f}" r="{head_r:.1f}" fill="{skin}"/>',
        f'<path d="M{x - head_r:.1f} {top + head_r:.1f} a{head_r:.1f} {head_r:.1f} 0 0 1 {2 * head_r:.1f} 0 '
        f'q-{head_r:.1f} -{head_r * 0.5:.1f} -{2 * head_r:.1f} 0z" fill="{hair}"/>',
    ]
    if cap:
        parts.append(f'<rect x="{x - head_r - 1:.1f}" y="{top - 3:.1f}" width="{2 * head_r + 2:.1f}" height="{head_r * 0.8:.1f}" rx="4" fill="{cap}"/>')
    if stick:
        parts.append(f'<path d="M{x + 18 * s:.1f} {top + 2 * head_r + 18 * s:.1f} L{x + 24 * s:.1f} {y:.1f}" stroke="{NAVY}" stroke-width="3" stroke-linecap="round"/>')
    if child:
        parts.append(f'<circle cx="{x - 14 * s:.1f}" cy="{top + 2 * head_r + 12 * s:.1f}" r="{7 * s:.1f}" fill="{skin}"/>')
        parts.append(f'<rect x="{x - 22 * s:.1f}" y="{top + 2 * head_r + 18 * s:.1f}" width="{15 * s:.1f}" height="{16 * s:.1f}" rx="6" fill="{child}"/>')
    return "".join(parts)


def hero_queue() -> str:
    """Welcome scene: a rural hospital, a long queue, and a signpost pointing the way (disha)."""
    people = [
        _person(118, 300, SKIN[0], CORAL, sari=SUN, child=GREEN),
        _person(170, 300, SKIN[1], "#7C3AED", h=1.08, cap="#F8FAFC"),
        _person(222, 300, SKIN[2], SUN, sari=CORAL, hair="#9CA3AF", stick=True, h=0.95),
        _person(274, 300, SKIN[3], TEAL, h=1.04),
        _person(326, 300, SKIN[4], "#EC4899", sari="#7C3AED"),
    ]
    return f'''<svg class="art" viewBox="0 0 640 340" role="img" aria-label="Illustration: villagers queueing outside a rural hospital while a signpost points to the right OPD">
  <clipPath id="adclip1"><rect width="640" height="340" rx="28"/></clipPath><g clip-path="url(#adclip1)"><rect width="640" height="340" rx="28" fill="#F1F7FF"/>
  <circle cx="560" cy="70" r="34" fill="{SUN}"/>
  <path d="M0 300 H640 V340 H0Z" fill="#E2F0E3"/>
  <path d="M0 300 C140 286 260 292 380 298 S560 304 640 296" stroke="#BBDDBE" stroke-width="3" fill="none"/>
  <!-- hospital -->
  <rect x="410" y="128" width="190" height="172" rx="10" fill="#FFFFFF" stroke="{SKY}" stroke-width="3"/>
  <rect x="410" y="112" width="190" height="26" rx="8" fill="{BLUE}"/>
  <text x="505" y="130" text-anchor="middle" font-family="Inter,Arial,sans-serif" font-size="13" font-weight="800" fill="#fff" letter-spacing="2">HOSPITAL</text>
  <circle cx="505" cy="176" r="22" fill="{CORAL}"/>
  <rect x="500" y="162" width="10" height="28" rx="2" fill="#fff"/><rect x="491" y="171" width="28" height="10" rx="2" fill="#fff"/>
  <rect x="428" y="214" width="34" height="28" rx="4" fill="{SKY}"/><rect x="548" y="214" width="34" height="28" rx="4" fill="{SKY}"/>
  <rect x="486" y="226" width="38" height="74" rx="6" fill="{NAVY}"/>
  <!-- signpost: the "disha" -->
  <rect x="368" y="150" width="6" height="150" rx="3" fill="{NAVY}"/>
  <path d="M330 156 H404 L418 170 L404 184 H330Z" fill="{GREEN}"/>
  <text x="368" y="175" text-anchor="middle" font-family="Inter,Arial,sans-serif" font-size="13" font-weight="800" fill="#fff">OPD →</text>
  <path d="M396 196 H330 L316 210 L330 224 H396Z" fill="{BLUE}"/>
  <text x="358" y="215" text-anchor="middle" font-family="Inter,Arial,sans-serif" font-size="11" font-weight="800" fill="#fff">Casualty</text>
  <!-- queue -->
  {''.join(people)}
  <!-- speech bubble -->
  <rect x="40" y="96" width="150" height="58" rx="16" fill="#FFFFFF" stroke="{SKY}" stroke-width="2"/>
  <path d="M100 154 L112 170 L118 154Z" fill="#FFFFFF" stroke="{SKY}" stroke-width="2"/>
  <rect x="96" y="150" width="26" height="6" fill="#FFFFFF"/>
  <text x="115" y="122" text-anchor="middle" font-family="Noto Sans Devanagari,Inter,Arial,sans-serif" font-size="14" font-weight="700" fill="{INK}">किस काउंटर पर?</text>
  <text x="115" y="142" text-anchor="middle" font-family="Inter,Arial,sans-serif" font-size="11.5" fill="#475569">Which counter?</text>
</g></svg>'''


def doors_confusion() -> str:
    """Chapter 2: many OPD doors, one confused patient."""
    doors = [("❤", CORAL), ("🫁", BLUE), ("🦴", SUN), ("👁", TEAL), ("🧠", "#7C3AED")]
    d = "".join(
        f'<rect x="{40 + i * 74}" y="96" width="60" height="118" rx="8" fill="#FFFFFF" stroke="{c}" stroke-width="3"/>'
        f'<circle cx="{70 + i * 74}" cy="128" r="16" fill="{c}" opacity=".15"/>'
        f'<text x="{70 + i * 74}" y="134" text-anchor="middle" font-size="16">{e}</text>'
        f'<circle cx="{88 + i * 74}" cy="172" r="3" fill="{c}"/>'
        for i, (e, c) in enumerate(doors))
    return f'''<svg class="art" viewBox="0 0 440 260" role="img" aria-label="Illustration: a patient unsure which of many OPD doors to enter">
  <clipPath id="adclip2"><rect width="440" height="260" rx="24"/></clipPath><g clip-path="url(#adclip2)"><rect width="440" height="260" rx="24" fill="#FFF7ED"/>
  <path d="M0 214 H440 V260 H0Z" fill="#FED7AA"/>
  {d}
  {_person(214, 248, SKIN[1], BLUE, h=0.7)}
  <text x="244" y="176" font-family="Inter,Arial,sans-serif" font-size="26" font-weight="800" fill="{CORAL}">?</text>
  <text x="174" y="184" font-family="Inter,Arial,sans-serif" font-size="20" font-weight="800" fill="{SUN}">?</text>
</g></svg>'''


def phone_guidance() -> str:
    """Chapter 3: a phone showing the answer, an arrow to the right door."""
    return f'''<svg class="art" viewBox="0 0 440 260" role="img" aria-label="Illustration: a phone shows the right OPD and an arrow leads to its door">
  <clipPath id="adclip3"><rect width="440" height="260" rx="24"/></clipPath><g clip-path="url(#adclip3)"><rect width="440" height="260" rx="24" fill="#ECFDF5"/>
  <rect x="56" y="30" width="130" height="210" rx="22" fill="{NAVY}"/>
  <rect x="66" y="48" width="110" height="176" rx="12" fill="#FFFFFF"/>
  <rect x="76" y="60" width="84" height="26" rx="10" fill="#F1F5F9"/>
  <text x="118" y="77" text-anchor="middle" font-family="Inter,Arial,sans-serif" font-size="9" fill="#334155">pet mein jalan…</text>
  <rect x="76" y="96" width="90" height="20" rx="8" fill="{MINT}"/>
  <text x="121" y="110" text-anchor="middle" font-family="Inter,Arial,sans-serif" font-size="9" font-weight="700" fill="{TEAL}">✓ no emergency</text>
  <rect x="76" y="124" width="90" height="44" rx="10" fill="{BLUE}"/>
  <text x="121" y="142" text-anchor="middle" font-family="Inter,Arial,sans-serif" font-size="9" fill="#DBEAFE">Go to</text>
  <text x="121" y="158" text-anchor="middle" font-family="Inter,Arial,sans-serif" font-size="11" font-weight="800" fill="#fff">Gastro OPD</text>
  <rect x="76" y="176" width="60" height="8" rx="4" fill="#E2E8F0"/><rect x="76" y="190" width="80" height="8" rx="4" fill="#E2E8F0"/>
  <path d="M200 140 C250 110 280 110 318 128" stroke="{GREEN}" stroke-width="5" fill="none" stroke-linecap="round" stroke-dasharray="2 12"/>
  <path d="M312 116 L330 132 L308 140Z" fill="{GREEN}"/>
  <rect x="330" y="80" width="74" height="130" rx="10" fill="#FFFFFF" stroke="{GREEN}" stroke-width="4"/>
  <rect x="340" y="92" width="54" height="22" rx="6" fill="{GREEN}"/>
  <text x="367" y="107" text-anchor="middle" font-family="Inter,Arial,sans-serif" font-size="10" font-weight="800" fill="#fff">OPD 4</text>
  <circle cx="392" cy="160" r="4" fill="{GREEN}"/>
  <circle cx="300" cy="60" r="16" fill="{SUN}"/>
</g></svg>'''


def asha_village() -> str:
    """ASHA worker with a clipboard in front of village huts."""
    return f'''<svg class="art" viewBox="0 0 440 260" role="img" aria-label="Illustration: an ASHA health worker with a clipboard in a village">
  <clipPath id="adclip4"><rect width="440" height="260" rx="24"/></clipPath><g clip-path="url(#adclip4)"><rect width="440" height="260" rx="24" fill="#EEF2FF"/>
  <path d="M0 214 H440 V260 H0Z" fill="#E2F0E3"/>
  <path d="M250 214 V150 L300 112 L350 150 V214Z" fill="#FDE68A"/><path d="M240 154 L300 104 L360 154" stroke="{CORAL}" stroke-width="10" fill="none" stroke-linejoin="round"/>
  <rect x="290" y="172" width="22" height="42" rx="3" fill="{NAVY}"/>
  <path d="M352 214 V168 L384 144 L416 168 V214Z" fill="#FBCFE8"/><path d="M346 170 L384 138 L422 170" stroke="#7C3AED" stroke-width="8" fill="none" stroke-linejoin="round"/>
  {_person(140, 236, SKIN[2], "#EC4899", sari=TEAL, h=1.05)}
  <rect x="152" y="152" width="26" height="34" rx="4" fill="#FFFFFF" stroke="{NAVY}" stroke-width="2"/>
  <rect x="157" y="160" width="16" height="3" fill="{BLUE}"/><rect x="157" y="167" width="12" height="3" fill="{BLUE}"/><rect x="157" y="174" width="16" height="3" fill="{CORAL}"/>
  {_person(206, 236, SKIN[0], SUN, h=0.86, hair="#9CA3AF", stick=True)}
  <circle cx="60" cy="58" r="22" fill="{SUN}"/>
</g></svg>'''


def lab_report() -> str:
    """A lab report sheet with a highlighted value and a translated note."""
    return f'''<svg class="art" viewBox="0 0 440 260" role="img" aria-label="Illustration: a lab report with one value explained in Hindi">
  <clipPath id="adclip5"><rect width="440" height="260" rx="24"/></clipPath><g clip-path="url(#adclip5)"><rect width="440" height="260" rx="24" fill="#FFF1F2"/>
  <rect x="70" y="28" width="170" height="206" rx="12" fill="#FFFFFF" stroke="#FECDD3" stroke-width="2"/>
  <rect x="86" y="44" width="90" height="10" rx="5" fill="{NAVY}"/>
  {''.join(f'<rect x="86" y="{70 + i * 22}" width="{110 - (i % 3) * 18}" height="8" rx="4" fill="#E2E8F0"/>' for i in range(7))}
  <rect x="80" y="110" width="150" height="20" rx="6" fill="{SUN}" opacity=".35"/>
  <text x="88" y="124" font-family="Inter,Arial,sans-serif" font-size="11" font-weight="800" fill="{INK}">HbA1c  7.9 %  ▲</text>
  <path d="M236 120 C270 110 280 100 300 96" stroke="{CORAL}" stroke-width="4" fill="none" stroke-linecap="round"/>
  <rect x="270" y="52" width="140" height="92" rx="16" fill="{CORAL}"/>
  <text x="340" y="82" text-anchor="middle" font-family="Noto Sans Devanagari,Inter,Arial,sans-serif" font-size="13" font-weight="700" fill="#fff">3 महीने की औसत</text>
  <text x="340" y="102" text-anchor="middle" font-family="Noto Sans Devanagari,Inter,Arial,sans-serif" font-size="13" font-weight="700" fill="#fff">शुगर ज़्यादा है</text>
  <text x="340" y="126" text-anchor="middle" font-family="Inter,Arial,sans-serif" font-size="10.5" fill="#FFE4E6">→ Endocrinology OPD</text>
</g></svg>'''
