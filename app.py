"""
ArogyaDisha (आरोग्य-दिशा) — Multilingual Citizen Health & OPD Triage Portal.

Streamlit app. Run:  streamlit run app.py

Hackathon prototype for the BharatGen Embeddathon (Techfest 2026, IIT Bombay).
Not an official government service and not medical advice.

The only AI model used is bharatgenai/Param2-Embedding-1.4B, reached solely via
embedder.Param2Embedder._post_embeddings. All ranking below is numpy cosine math.
"""

from __future__ import annotations

import html
import json
import math
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from build_index import THRESHOLDS, VectorIndex
from data import knowledge_base as kb
from embedder import IST, SOURCE_CACHE, SOURCE_LIVE, SOURCE_NGRAM, Param2Embedder, QueryEmbedding
from evaluate import RESULTS_PATH, evaluate
import ui_art

try:  # optional UI components (pure front-end widgets, no AI); the app falls back to built-ins if missing
    from streamlit_option_menu import option_menu
except ImportError:  # pragma: no cover
    option_menu = None

_ST_VER = tuple(int(x) for x in re.findall(r"\d+", st.__version__)[:2])
# Streamlit >= 1.50 uses width="stretch"; older releases use use_container_width=True
STRETCH = {"width": "stretch"} if _ST_VER >= (1, 50) else {"use_container_width": True}

st.set_page_config(
    page_title="ArogyaDisha | आरोग्य-दिशा",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Design Tokens & Clinical SaaS Palette
# ---------------------------------------------------------------------------
PRIMARY = "#0F4C81"
PRIMARY_DARK = "#0A365C"
MINT = "#0D9488"
MINT_SOFT = "#F0FDFA"
CANVAS = "#F8FAFC"
SURFACE = "#FFFFFF"
BORDER = "#E2E8F0"
TEXT_MAIN = "#0F172A"
TEXT_BODY = "#1E293B"
TEXT_MUTED = "#64748B"

INDIC_FONTS = ("'Noto Sans Devanagari', 'Noto Sans Tamil', 'Noto Sans Bengali', 'Noto Sans Telugu', "
               "'Noto Sans Gujarati', 'Noto Sans Kannada', 'Noto Sans Malayalam'")
BODY_FONT = f"'Inter', {INDIC_FONTS}, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
HEAD_FONT = f"'Plus Jakarta Sans', 'Inter', {INDIC_FONTS}, -apple-system, 'Segoe UI', sans-serif"

SERIES = ["#0F4C81", "#0D9488", "#38BDF8"]  # clinical SaaS categorical palette

LANG_BADGES = {
    "हिन्दी": "HI",
    "मराठी": "MR",
    "தமிழ்": "TA",
    "বাংলা": "BN",
    "తెలుగు": "TE",
    "Hinglish": "HINGLISH",
}

# ---------------------------------------------------------------------------
# Interface strings (English / हिन्दी)
# ---------------------------------------------------------------------------
T = {
    "en": {
        "brand_sub": "Multilingual Citizen OPD Triage & Lab Report Decoder",
        "lang_label": "Language",
        "strip": [
            ("22 Indian Languages Supported", "Hindi, Marathi, Tamil, Bengali, Telugu, Hinglish & more"),
            ("Emergency Red-Flag Guardrail Active", "12 acute clinical patterns + deterministic safety rules"),
            ("Zero-LLM Deterministic Retrieval", "Pre-authored clinical cards · Cosine similarity · No hallucination"),
        ],
        "tab1": "🩺 Symptom → OPD Triage",
        "tab2": "🧪 Lab Report Decoder",
        "tab3": "📊 Benchmark (for judges)",
        "t1_intro": "Describe your symptoms in any Indian language or Hinglish. We check for emergency red-flag signs first, then route you to the right hospital OPD.",
        "samples": "1-click regional samples (no regional keyboard needed)",
        "symptom_box": "Describe your symptoms",
        "symptom_ph": "e.g. मुझे तीन दिन से बुखार है और बदन में दर्द है — or Hinglish / Marathi / Tamil / Bengali / Telugu",
        "find_opd": "Find Recommended OPD",
        "empty": "Please type your symptoms or tap a sample chip above.",
        "emergency": "EMERGENCY TRIAGE ALERT — VISIT CASUALTY IMMEDIATELY",
        "matched_sign": "Matched emergency warning sign",
        "call_108": "Call 108 Ambulance",
        "call_112": "Dial 112 Emergency",
        "routine_after": "Routine OPD guidance is shown below only for reference after seeking emergency medical attention.",
        "low_conf_title": "Low Match Confidence — General Medicine Recommended",
        "low_conf": "Your symptoms are broad or non-specific. Please visit the General Medicine OPD for a safe in-person clinical examination.",
        "recommended": "Recommended Consultation OPD",
        "match": "Match score (cosine)",
        "unsure_title": "Two departments matched almost equally — start at General Medicine",
        "caution_title": "This could be urgent",
        "caution_body": "Your words are close to an emergency sign. See a doctor today, and call 108 if it gets worse. OPD guidance is below.",
        "caution_summary": "⚠️ See a doctor today · 108 if worse",
        "unsure": "Your words matched {a} and {b} almost equally, and they treat very different problems. A General Medicine doctor can examine you and refer you to the right one.",
        "kw_note": "Also matched a common everyday phrase for this department (fixed keyword rule).",
        "close_diff": "Close Differential",
        "close_diff_note": "within {diff:.1f}% of primary OPD",
        "other_opds": "Other differential OPDs",
        "conditions": "Closest Condition Care Cards",
        "dos": "Recommended (Do)",
        "donts": "Avoid (Don't)",
        "warning": "Seek Emergency Care If",
        "pmjay_yes": "PM-JAY Eligible (Hospitalisation)",
        "pmjay_no": "OPD Care (Non-PM-JAY)",
        "jan": "Jan Aushadhi Generics",
        "programme": "National Programme",
        "t2_intro": "Paste or tap a finding from your lab or imaging report. Get a plain-language explanation in your language and the right specialist OPD.",
        "lab_samples": "Common lab findings (1-click)",
        "lab_box": "Lab or imaging report term",
        "lab_ph": "e.g. Elevated Serum Creatinine",
        "out_lang": "Explain in language",
        "decode": "Decode Lab Finding",
        "lab_low": "Low match confidence. Please show the full printed report to a General Medicine doctor.",
        "other_matches": "Other possible lab matches",
        "specialist_callout": "Recommended Specialist OPD",
        "footer": "Hackathon prototype built for the BharatGen Embeddathon, Techfest 2026 (IIT Bombay). This is <b>not</b> an official Government of India, NHA or ABDM service and does <b>not</b> provide medical advice or diagnosis. Clinical content is a draft pending clinician review. In an emergency dial <b>108</b> or <b>112</b>; for mental-health support call Tele-MANAS <b>14416</b>.",
    },
    "hi": {
        "brand_sub": "बहुभाषी नागरिक ओपीडी ट्राइएज एवं लैब रिपोर्ट डिकोडर",
        "lang_label": "भाषा",
        "strip": [
            ("22 भारतीय भाषाएं समर्थित", "हिन्दी, मराठी, तमिल, बांग्ला, तेलुगु, हिंग्लिश व अन्य"),
            ("आपातकालीन रेड-फ़्लैग गार्डरेल सक्रिय", "12 गंभीर संकेत पैटर्न + नियतात्मक सुरक्षा नियम"),
            ("ज़िरो-LLM नियतात्मक रिट्रीवल", "पूर्व-समीक्षित क्लिनिकल कार्ड · कोसाइन स्कोर · कोई भ्रामक उत्तर नहीं"),
        ],
        "tab1": "🩺 लक्षण → ओपीडी ट्राइएज",
        "tab2": "🧪 लैब रिपोर्ट समझें",
        "tab3": "📊 बेंचमार्क (निर्णायकों हेतु)",
        "t1_intro": "किसी भी भारतीय भाषा या हिंग्लिश में अपने लक्षण लिखें। पहले हम आपातकालीन चेतावनी संकेतों की जांच करते हैं, फिर सही अस्पताल ओपीडी बताते हैं।",
        "samples": "1-क्लिक क्षेत्रीय नमूने (क्षेत्रीय कीबोर्ड की ज़रूरत नहीं)",
        "symptom_box": "अपने लक्षण बताएं",
        "symptom_ph": "उदा. मुझे तीन दिन से बुखार है और बदन में दर्द है — या हिंग्लिश / मराठी / तमिल / बांग्ला / तेलुगु",
        "find_opd": "सही ओपीडी खोजें",
        "empty": "कृपया लक्षण लिखें या ऊपर से कोई नमूना चुनें।",
        "emergency": "आपातकालीन चेतावनी — तुरंत नज़दीकी कैज़ुअल्टी / इमरजेंसी जाएं",
        "matched_sign": "मिलता-जुलता आपातकालीन चेतावनी संकेत",
        "call_108": "108 एम्बुलेंस कॉल करें",
        "call_112": "112 आपातकाल डायल करें",
        "routine_after": "नीचे दिए गए सामान्य ओपीडी सुझाव केवल जानकारी के लिए हैं; पहले आपातकालीन इलाज लें।",
        "low_conf_title": "कम मिलान विश्वसनीयता — जनरल मेडिसिन सलाह",
        "low_conf": "लक्षण व्यापक या अस्पष्ट हैं। सुरक्षित क्लिनिकल जांच के लिए कृपया जनरल मेडिसिन ओपीडी जाएं।",
        "recommended": "सुझाई गई परामर्श ओपीडी",
        "match": "अर्थ-मिलान स्कोर",
        "unsure_title": "दो विभाग लगभग बराबर मिले — पहले जनरल मेडिसिन जाएं",
        "caution_title": "यह गंभीर हो सकता है",
        "caution_body": "आपके लक्षण एक आपातकालीन संकेत से मिलते-जुलते हैं। आज ही डॉक्टर को दिखाएं, और हालत बिगड़े तो 108 पर कॉल करें। ओपीडी सुझाव नीचे है।",
        "caution_summary": "⚠️ आज ही डॉक्टर को दिखाएं · बिगड़े तो 108",
        "unsure": "आपके शब्द {a} और {b} से लगभग बराबर मिले, जो अलग-अलग समस्याओं का इलाज करते हैं। जनरल मेडिसिन डॉक्टर जांच कर सही विभाग में भेजेंगे।",
        "kw_note": "इस विभाग के आम बोलचाल के शब्द से भी मेल हुआ (तय कीवर्ड नियम)।",
        "close_diff": "निकटतम विकल्प (Close Differential)",
        "close_diff_note": "मुख्य ओपीडी से केवल {diff:.1f}% अंतर",
        "other_opds": "अन्य संभावित ओपीडी विकल्प",
        "conditions": "सबसे नज़दीकी स्वास्थ्य स्थिति कार्ड",
        "dos": "करें (Do)",
        "donts": "न करें (Don't)",
        "warning": "आपातकाल जाएं यदि",
        "pmjay_yes": "पीएम-जय पात्र (भर्ती हेतु)",
        "pmjay_no": "ओपीडी देखभाल (पीएम-जय नहीं)",
        "jan": "जन औषधि जेनेरिक श्रेणी",
        "programme": "राष्ट्रीय स्वास्थ्य कार्यक्रम",
        "t2_intro": "अपनी लैब या जांच रिपोर्ट का शब्द लिखें या चुनें। सरल भाषा में अर्थ और सही विशेषज्ञ ओपीडी जानें।",
        "lab_samples": "सामान्य लैब निष्कर्ष (1-क्लिक)",
        "lab_box": "लैब रिपोर्ट शब्द",
        "lab_ph": "उदा. Elevated Serum Creatinine",
        "out_lang": "इस भाषा में समझाएं",
        "decode": "लैब रिपोर्ट समझाएं",
        "lab_low": "कम मिलान विश्वसनीयता। कृपया पूरी रिपोर्ट जनरल मेडिसिन डॉक्टर को दिखाएं।",
        "other_matches": "अन्य संभावित मिलान",
        "specialist_callout": "सुझाए गए विशेषज्ञ ओपीडी",
        "footer": "भारतजेन एम्बेडथॉन, टेकफेस्ट 2026 (आईआईटी बॉम्बे) के लिए बना हैकथॉन प्रोटोटाइप। यह भारत सरकार, एनएचए या एबीडीएम की आधिकारिक सेवा <b>नहीं</b> है और चिकित्सा सलाह या निदान <b>नहीं</b> देता। चिकित्सीय सामग्री डॉक्टर की समीक्षा हेतु लंबित ड्राफ्ट है। आपातकाल में <b>108</b> या <b>112</b> डायल करें; मानसिक स्वास्थ्य सहायता: टेली-मानस <b>14416</b>।",
    },
}

CONSULT = {
    "en": "Recommended Specialist", "hi": "किसे दिखाएं", "mr": "कोणाला दाखवावे", "ta": "யாரை அணுகுவது",
    "bn": "কাকে দেখাবেন", "te": "ఎవరిని సంప్రదించాలి", "gu": "કોને બતાવવું", "kn": "ಯಾರನ್ನು ಸಂಪರ್ಕಿಸಬೇಕು", "ml": "ആരെ കാണണം",
}

URGENCY = {
    "routine": {
        "en": "Routine visit", "hi": "सामान्य जांच", "mr": "नियमित तपासणी", "ta": "வழக்கமான பரிசோதனை",
        "bn": "নিয়মিত দেখানো", "te": "సాధారణ సందర్శన", "gu": "સામાન્ય તપાસ", "kn": "ಸಾಮಾನ್ಯ ಭೇಟಿ", "ml": "സാധാരണ സന്ദർശനം",
    },
    "soon": {
        "en": "See a doctor within a few days", "hi": "कुछ दिनों में डॉक्टर को दिखाएं", "mr": "काही दिवसांत डॉक्टरांना दाखवा",
        "ta": "சில நாட்களில் மருத்துவரைப் பார்க்கவும்", "bn": "কয়েক দিনের মধ্যে ডাক্তার দেখান", "te": "కొన్ని రోజుల్లో డాక్టర్‌ను కలవండి",
        "gu": "થોડા દિવસમાં ડૉક્ટરને બતાવો", "kn": "ಕೆಲವು ದಿನಗಳಲ್ಲಿ ವೈದ್ಯರನ್ನು ಕಾಣಿರಿ", "ml": "ഏതാനും ദിവസത്തിനകം ഡോക്ടറെ കാണുക",
    },
    "urgent": {
        "en": "Urgent: see a doctor today", "hi": "तुरंत: आज ही डॉक्टर को दिखाएं", "mr": "तातडीचे: आजच डॉक्टरांना दाखवा",
        "ta": "அவசரம்: இன்றே மருத்துவரைப் பார்க்கவும்", "bn": "জরুরি: আজই ডাক্তার দেখান", "te": "అత్యవసరం: ఈరోజే డాక్టర్‌ను కలవండి",
        "gu": "તાત્કાલિક: આજે જ ડૉક્ટરને બતાવો", "kn": "ತುರ್ತು: ಇಂದೇ ವೈದ್ಯರನ್ನು ಕಾಣಿರಿ", "ml": "അടിയന്തരം: ഇന്നുതന്നെ ഡോക്ടറെ കാണുക",
    },
}

# ---------------------------------------------------------------------------
# Website strings: navigation, hero, patient details, age rules, footer
# ---------------------------------------------------------------------------
T["en"].update({
    "nav": {"home": "Home", "triage": "Symptom Check", "asha": "ASHA Mode", "lab": "Lab Report", "bench": "Benchmark", "about": "About"},
    "a_title": "Frontline worker referral",
    "a_sub": "For ASHA, ANM and other community health workers screening a patient. It ends with a printable bilingual referral slip for the hospital counter.",
    "a_intro": "Screen a patient in the village, catch emergencies early, and hand over a bilingual referral slip that tells the hospital counter which OPD to send them to.",
    "a_worker": "Health worker name", "a_worker_ph": "e.g. Meena (ASHA)", "a_worker_id": "Worker ID (optional)",
    "a_village": "Village / Sub-centre", "a_village_ph": "e.g. Khed, Sub-centre 3",
    "a_sex": "Sex", "a_sex_opts": ["Female", "Male", "Other"],
    "a_consent": "The patient (or guardian) agreed to share these details for the referral slip.",
    "a_err_worker": "Please enter the health worker's name.",
    "a_by": "Referred by",
    "a_greet": "Describe {name}'s symptoms in their own words.",
    "a_symptom_box": "Patient's complaint, in their own words",
    "a_find": "Screen and prepare referral slip",
    "a_step3": "Referral slip",
    "a_slip_title": "Bilingual referral slip ready",
    "a_slip_note": "English + हिन्दी. Download it, open it and press Ctrl+P (on a phone: Share → Print). Patient details exist only in this file and this browser session.",
    "a_slip_preview": "Preview referral slip",
    "a_slip_dl": "Download referral slip (printable)",
    "rail": ["Welcome", "About you", "Guidance"],
    "w_eyebrow": "आरोग्य-दिशा · the way to the right care",
    "w_title": "Long queue. Wrong counter. A day lost.",
    "w_sub": "At a busy hospital, the hardest question often comes first: which OPD do I stand in? ArogyaDisha listens to your symptoms in your own language and points you the right way, with emergencies checked first.",
    "w_begin": "Begin →",
    "w_skip": "Skip to the tools",
    "chapters": [
        ("Chapter 1", "Eighteen doors, one worried patient",
         "A district hospital has many departments. People describe pain in Hindi, Tamil, Bengali or Hinglish, not in medical terms. Standing in the wrong line can cost a day's wages and delay care.",
         "doors"),
        ("Chapter 2", "Say it your way. Get pointed the right way.",
         "Type or tap your symptoms. Param 2 compares their meaning with every department and condition card. Warning signs are checked first, and if the match is unclear we say so and send you to General Medicine.",
         "phone"),
    ],
    "w_more_title": "Built for the whole journey",
    "w_more": [("asha", "For ASHA workers", "Screen a patient in the village and print a bilingual referral slip."),
               ("lab", "For lab reports", "Understand a report term in 9 Indian languages."),
               ("proof", "For judges and doctors", "See the cross-lingual map and the calibration curves.")],
    "w_end_title": "Ready? Let's find the right OPD together.",
    "w_end_sub": "It takes under a minute. Your details stay in this browser session only.",
    "i_title": "Who are we helping today?",
    "i_sub": "Pick one. This only changes the questions we ask; everything stays on this device.",
    "i_patient": "Myself or my family", "i_patient_sub": "I want to know which OPD to visit.",
    "i_asha": "I'm an ASHA / health worker", "i_asha_sub": "I'm screening a patient and need a referral slip.",
    "i_back": "← Back to the story", "i_selected": "✓ Selected", "i_choose": "Choose this →",
    "replay": "↺ Replay the story",
    "guide": "Guide",
    "tour_title": "Quick guide",
    "tour": [
        ("Welcome aboard 👋", "This 4-step guide shows you around. You can open it again any time from the Guide button at the top."),
        ("Say it your way", "Type symptoms in any Indian language or Hinglish, or tap one of the sample chips. No special keyboard needed."),
        ("Emergencies come first", "If your words sound like an emergency, a red banner appears before anything else, with one-tap 108 and 112 buttons."),
        ("Explore the rest", "Use the top menu: ASHA Mode for health workers, Lab Report to understand a report, and Benchmark for the proof behind the answers."),
    ],
    "tour_next": "Next →", "tour_back": "← Back", "tour_skip": "Skip guide", "tour_done": "Start using ArogyaDisha",
    "trust": ["One AI model, no chatbot", "Works offline at a rural PHC", "Your details never leave this session"],
    "langs_label": "Understands symptoms written in",
    "preview_title": "Live triage preview",
    "preview_q": "“2 din se loose motion ho rahe hain, kamzori bhi hai”",
    "preview_steps": [("Emergency check", "No warning signs matched"), ("Best OPD", "Gastroenterology"),
                      ("Guidance", "ORS, dos and don'ts, PM-JAY, Jan Aushadhi")],
    "feat_eyebrow": "Why it stands out",
    "feat_title": "Four things a symptom checker usually gets wrong",
    "feat_sub": "Each one is built from a single embedding model and plain, inspectable maths.",
    "feats": [
        ("shield", "Emergency first, and honest when unsure",
         "Red-flag patterns plus keyword rules run before any routine advice. Weak or tied matches go to General Medicine instead of a guess.",
         "12 red flags · abstain + margin rules", "triage", "Run a symptom check"),
        ("users", "ASHA mode with a referral slip",
         "A frontline worker screens a patient in the village and prints a bilingual (English + हिन्दी) slip for the hospital counter.",
         "Printable · nothing stored", "asha", "Open ASHA mode"),
        ("flask", "Lab reports in the patient's own script",
         "Type a term from the report and get a plain explanation in 9 Indian languages, plus which specialist to see.",
         "36 terms · 9 languages", "lab", "Decode a report"),
        ("globe", "Proof it understands meaning, not script",
         "The same symptom written in 7 languages lands in the same place on a map of Param 2's vectors.",
         "Cross-lingual map · calibration curves", "bench", "See the evidence"),
    ],
    "cta_band_title": "Feeling unwell? Find the right OPD in under a minute.",
    "cta_band_sub": "Free, private, and in your own language. In an emergency, call 108 or 112 first.",
    "try_title": "Try in 1 tap",
    "try_sub": "Pre-computed with Param 2, so these work even offline.",
    "try_items": ["Hinglish emergency", "Tamil migraine", "ASHA referral · Bengali", "Decode HbA1c"],
    "hero_eyebrow": "BharatGen Embeddathon · Techfest 2026 · IIT Bombay",
    "hero_title": "The right OPD, first time.<br>In your own language.",
    "hero_sub": "Describe how you feel in Hindi, Tamil, Marathi, Bengali, Telugu or Hinglish. ArogyaDisha checks for emergency warning signs first, then tells you which hospital OPD to visit and explains your lab report in plain words.",
    "cta_triage": "Start symptom check →",
    "cta_lab": "Decode a lab report",
    "hero_example": "Example",
    "stat_lang": "Indian languages + English understood by Param 2",
    "stat_opd": "OPD routing accuracy (Top-1, 50 cross-lingual queries)",
    "stat_rf": "Emergency red-flag patterns checked first",
    "stat_llm": "LLMs used: every answer is pre-written and reviewable",
    "how_title": "How it works",
    "how": [
        ("1", "Tell us about the patient", "Name, age and location stay in this browser session only. They are never stored or sent to the AI model."),
        ("2", "Describe the symptoms", "Type in any Indian language or Hinglish, or tap a sample. No regional keyboard needed."),
        ("3", "Get safe guidance", "Emergency check first, then the right OPD, care tips, PM-JAY coverage and a printable pre-visit summary."),
    ],
    "why_title": "Built for safety, not guesswork",
    "why": [
        ("shield", "Emergency first", "12 acute warning patterns plus keyword rules run before any routine advice, with 108 / 112 one tap away."),
        ("target", "Abstains when unsure", "If the match is weak, ArogyaDisha says so and sends you to General Medicine instead of guessing."),
        ("search", "Fully auditable", "One embedding model, one API call site, plain cosine math. No text is ever generated."),
        ("wifi", "Works offline", "All knowledge is pre-embedded, so the portal keeps working at a rural PHC with no API access."),
    ],
    "step1": "Patient details", "step2": "Symptoms", "step3": "OPD guidance",
    "p_title": "Who is unwell?",
    "p_sub": "Enter the details of the person who needs care. This helps us apply simple age-based routing rules and prepare your pre-visit summary.",
    "p_name": "Full name", "p_name_ph": "e.g. Sunita Devi",
    "p_age": "Age (years)", "p_state": "State / UT", "p_state_ph": "Select state or UT",
    "p_city": "District / City", "p_city_ph": "e.g. Pune",
    "p_consent": "I understand ArogyaDisha gives guidance only and is not a diagnosis or medical advice.",
    "p_privacy": "🔒 Private by design: these details stay in this browser session, are never saved, and are never sent to the AI model. Only your symptom text is embedded.",
    "p_continue": "Continue to symptoms →",
    "p_guest": "Skip and try as guest",
    "p_err_name": "Please enter the patient's name.",
    "p_err_age": "Please enter the patient's age.",
    "p_err_consent": "Please tick the confirmation box to continue.",
    "p_edit": "Edit details", "p_guest_chip": "Guest session",
    "greet": "Namaste {name}, tell us what is bothering you.",
    "greet_guest": "Tell us what is bothering you.",
    "years": "yrs",
    "age_child": "Age rule applied: patients under 14 are usually seen in the Paediatrics OPD first. Symptom match pointed to {opd}.",
    "age_adult_peds": "Age rule applied: Paediatrics OPD treats children, so an adult patient is routed to General Medicine. Symptom match pointed to {opd}.",
    "age_senior": "Senior citizen (60+): ask at the registration counter for the senior-citizen queue, where available.",
    "summary_title": "Pre-visit summary",
    "summary_note": "Show this at the hospital registration counter. Guidance only, not a medical record or prescription.",
    "summary_dl": "Download summary (.txt)",
    "summary_patient": "Patient", "summary_location": "Location", "summary_date": "Prepared",
    "summary_symptoms": "Reported symptoms", "summary_opd": "Suggested OPD", "summary_alert": "Emergency warning",
    "about_title": "About ArogyaDisha",
    "f_col1": "ArogyaDisha", "f_col2": "Emergency numbers", "f_col3": "Technology",
    "f_tagline": "A multilingual bridge between citizens and hospital OPDs.",
    "f_tech": "BharatGen Param 2 Embedding (1.4B) · cosine retrieval · Streamlit",
})

T["hi"].update({
    "nav": {"home": "होम", "triage": "लक्षण जांच", "asha": "आशा मोड", "lab": "लैब रिपोर्ट", "bench": "बेंचमार्क", "about": "परिचय"},
    "a_title": "स्वास्थ्य कार्यकर्ता रेफ़रल",
    "a_sub": "आशा, एएनएम व अन्य सामुदायिक स्वास्थ्य कार्यकर्ताओं के लिए। अंत में अस्पताल काउंटर के लिए प्रिंट करने योग्य द्विभाषी रेफ़रल पर्ची मिलती है।",
    "a_intro": "गांव में मरीज़ की जांच करें, आपात स्थिति जल्दी पहचानें, और द्विभाषी रेफ़रल पर्ची दें जो अस्पताल काउंटर को बताए कि किस ओपीडी में भेजना है।",
    "a_worker": "स्वास्थ्य कार्यकर्ता का नाम", "a_worker_ph": "उदा. मीना (आशा)", "a_worker_id": "कार्यकर्ता आईडी (वैकल्पिक)",
    "a_village": "गांव / उप-केंद्र", "a_village_ph": "उदा. खेड़, उप-केंद्र 3",
    "a_sex": "लिंग", "a_sex_opts": ["महिला", "पुरुष", "अन्य"],
    "a_consent": "मरीज़ (या अभिभावक) ने रेफ़रल पर्ची के लिए ये विवरण साझा करने की सहमति दी है।",
    "a_err_worker": "कृपया स्वास्थ्य कार्यकर्ता का नाम भरें।",
    "a_by": "रेफ़र करने वाले",
    "a_greet": "{name} के लक्षण उनके अपने शब्दों में लिखें।",
    "a_symptom_box": "मरीज़ की शिकायत, उनके अपने शब्दों में",
    "a_find": "जांचें और रेफ़रल पर्ची बनाएं",
    "a_step3": "रेफ़रल पर्ची",
    "a_slip_title": "द्विभाषी रेफ़रल पर्ची तैयार है",
    "a_slip_note": "अंग्रेज़ी + हिन्दी। डाउनलोड करें, खोलें और Ctrl+P दबाएं (फ़ोन पर: Share → Print)। मरीज़ का विवरण केवल इस फ़ाइल और इस ब्राउज़र सत्र में है।",
    "a_slip_preview": "रेफ़रल पर्ची देखें",
    "a_slip_dl": "रेफ़रल पर्ची डाउनलोड करें (प्रिंट योग्य)",
    "rail": ["स्वागत", "आपके बारे में", "मार्गदर्शन"],
    "w_eyebrow": "आरोग्य-दिशा · सही इलाज की दिशा",
    "w_title": "लंबी कतार। गलत काउंटर। पूरा दिन बर्बाद।",
    "w_sub": "भीड़ भरे अस्पताल में सबसे कठिन सवाल अक्सर पहला होता है: किस ओपीडी की लाइन में लगूं? आरोग्य-दिशा आपकी भाषा में आपके लक्षण सुनता है, पहले आपातकाल जांचता है और सही दिशा बताता है।",
    "w_begin": "शुरू करें →",
    "w_skip": "सीधे टूल पर जाएं",
    "chapters": [
        ("अध्याय 1", "अठारह दरवाज़े, एक परेशान मरीज़",
         "ज़िला अस्पताल में कई विभाग होते हैं। लोग दर्द हिन्दी, तमिल, बांग्ला या हिंग्लिश में बताते हैं, डॉक्टरी शब्दों में नहीं। गलत लाइन में लगने से एक दिन की मज़दूरी और इलाज का समय दोनों जाते हैं।",
         "doors"),
        ("अध्याय 2", "अपनी भाषा में बताइए, सही दिशा पाइए।",
         "लक्षण लिखें या टैप करें। Param 2 उनका अर्थ हर विभाग और बीमारी कार्ड से मिलाता है। पहले चेतावनी संकेत जांचे जाते हैं, और मिलान साफ़ न हो तो हम बताते हैं और जनरल मेडिसिन भेजते हैं।",
         "phone"),
    ],
    "w_more_title": "पूरी यात्रा के लिए बना",
    "w_more": [("asha", "आशा कार्यकर्ताओं के लिए", "गांव में मरीज़ की जांच कर द्विभाषी रेफ़रल पर्ची प्रिंट करें।"),
               ("lab", "लैब रिपोर्ट के लिए", "रिपोर्ट का शब्द 9 भारतीय भाषाओं में समझें।"),
               ("proof", "जज और डॉक्टरों के लिए", "बहुभाषी नक्शा और कैलिब्रेशन ग्राफ़ देखें।")],
    "w_end_title": "तैयार हैं? चलिए साथ में सही ओपीडी ढूंढें।",
    "w_end_sub": "एक मिनट से कम लगता है। आपकी जानकारी केवल इसी ब्राउज़र सत्र में रहती है।",
    "i_title": "आज हम किसकी मदद कर रहे हैं?",
    "i_sub": "एक चुनें। इससे केवल सवाल बदलते हैं; सब कुछ इसी डिवाइस पर रहता है।",
    "i_patient": "मैं या मेरा परिवार", "i_patient_sub": "मुझे जानना है कि किस ओपीडी में जाना है।",
    "i_asha": "मैं आशा / स्वास्थ्य कार्यकर्ता हूं", "i_asha_sub": "मैं मरीज़ की जांच कर रही हूं और रेफ़रल पर्ची चाहिए।",
    "i_back": "← कहानी पर वापस", "i_selected": "✓ चुना गया", "i_choose": "यह चुनें →",
    "replay": "↺ कहानी फिर से देखें",
    "guide": "गाइड",
    "tour_title": "त्वरित गाइड",
    "tour": [
        ("स्वागत है 👋", "यह 4 चरणों की गाइड आपको सब दिखाएगी। ऊपर गाइड बटन से इसे कभी भी फिर खोल सकते हैं।"),
        ("अपनी भाषा में बताइए", "किसी भी भारतीय भाषा या हिंग्लिश में लक्षण लिखें, या कोई सैंपल चिप टैप करें। खास कीबोर्ड की ज़रूरत नहीं।"),
        ("आपातकाल सबसे पहले", "अगर आपके शब्द आपातकाल जैसे लगें, तो सबसे पहले लाल बैनर दिखता है, 108 और 112 के एक-टैप बटन के साथ।"),
        ("बाकी सब देखें", "ऊपर मेनू: स्वास्थ्य कार्यकर्ताओं के लिए आशा मोड, रिपोर्ट समझने के लिए लैब रिपोर्ट, और जवाबों के सबूत के लिए बेंचमार्क।"),
    ],
    "tour_next": "आगे →", "tour_back": "← पीछे", "tour_skip": "गाइड छोड़ें", "tour_done": "आरोग्य-दिशा शुरू करें",
    "trust": ["एक ही AI मॉडल, कोई चैटबॉट नहीं", "ग्रामीण PHC पर ऑफ़लाइन भी चलता है", "आपकी जानकारी इस सत्र से बाहर नहीं जाती"],
    "langs_label": "इन भाषाओं में लिखे लक्षण समझता है",
    "preview_title": "लाइव ट्राइएज झलक",
    "preview_q": "“2 din se loose motion ho rahe hain, kamzori bhi hai”",
    "preview_steps": [("आपातकाल जांच", "कोई चेतावनी संकेत नहीं"), ("सही ओपीडी", "पेट एवं लिवर रोग"),
                      ("मार्गदर्शन", "ORS, क्या करें-क्या न करें, पीएम-जय, जन औषधि")],
    "feat_eyebrow": "क्या खास है",
    "feat_title": "चार बातें जो लक्षण-जांच ऐप अक्सर गलत करते हैं",
    "feat_sub": "हर सुविधा एक ही एम्बेडिंग मॉडल और जांचने योग्य गणित से बनी है।",
    "feats": [
        ("shield", "पहले आपातकाल, और अनिश्चित होने पर ईमानदार",
         "सामान्य सलाह से पहले आपातकालीन संकेत और कीवर्ड नियम चलते हैं। कमज़ोर या बराबर मिलान पर अनुमान नहीं, जनरल मेडिसिन।",
         "12 आपातकालीन संकेत · abstain + margin नियम", "triage", "लक्षण जांच करें"),
        ("users", "आशा मोड और रेफ़रल पर्ची",
         "आशा कार्यकर्ता गांव में मरीज़ की जांच कर अस्पताल काउंटर के लिए द्विभाषी (English + हिन्दी) पर्ची प्रिंट करती हैं।",
         "प्रिंट योग्य · कुछ भी सेव नहीं", "asha", "आशा मोड खोलें"),
        ("flask", "मरीज़ की अपनी लिपि में लैब रिपोर्ट",
         "रिपोर्ट का शब्द लिखें और 9 भारतीय भाषाओं में आसान व्याख्या पाएं, साथ में किस विशेषज्ञ को दिखाना है।",
         "36 शब्द · 9 भाषाएं", "lab", "रिपोर्ट समझें"),
        ("globe", "सबूत कि यह लिपि नहीं, अर्थ समझता है",
         "7 भाषाओं में लिखा एक ही लक्षण Param 2 वेक्टर के नक्शे पर एक ही जगह आता है।",
         "बहुभाषी नक्शा · कैलिब्रेशन ग्राफ़", "bench", "सबूत देखें"),
    ],
    "cta_band_title": "तबीयत ठीक नहीं? एक मिनट में सही ओपीडी जानें।",
    "cta_band_sub": "मुफ़्त, निजी और आपकी भाषा में। आपात स्थिति में पहले 108 या 112 पर कॉल करें।",
    "try_title": "1 टैप में आज़माएं",
    "try_sub": "Param 2 से पहले से तैयार, इसलिए ऑफ़लाइन भी चलते हैं।",
    "try_items": ["हिंग्लिश आपातकाल", "तमिल माइग्रेन", "आशा रेफ़रल · बांग्ला", "HbA1c समझें"],
    "hero_eyebrow": "भारतजेन एम्बेडथॉन · टेकफेस्ट 2026 · आईआईटी बॉम्बे",
    "hero_title": "पहली बार में सही ओपीडी।<br>आपकी अपनी भाषा में।",
    "hero_sub": "हिन्दी, तमिल, मराठी, बांग्ला, तेलुगु या हिंग्लिश में बताएं कि आपको क्या हो रहा है। आरोग्य-दिशा पहले आपातकालीन संकेत जांचता है, फिर बताता है कि किस ओपीडी में जाना है और आपकी लैब रिपोर्ट आसान शब्दों में समझाता है।",
    "cta_triage": "लक्षण जांच शुरू करें →",
    "cta_lab": "लैब रिपोर्ट समझें",
    "hero_example": "उदाहरण",
    "stat_lang": "भारतीय भाषाएं + अंग्रेज़ी, Param 2 द्वारा समझी जाती हैं",
    "stat_opd": "ओपीडी रूटिंग सटीकता (टॉप-1, 50 बहुभाषी प्रश्न)",
    "stat_rf": "आपातकालीन संकेत पैटर्न, सबसे पहले जांचे जाते हैं",
    "stat_llm": "LLM उपयोग: हर उत्तर पहले से लिखा और जांचने योग्य",
    "how_title": "यह कैसे काम करता है",
    "how": [
        ("1", "मरीज़ के बारे में बताएं", "नाम, उम्र और स्थान केवल इसी ब्राउज़र सत्र में रहते हैं। ये न सहेजे जाते हैं, न एआई मॉडल को भेजे जाते हैं।"),
        ("2", "लक्षण बताएं", "किसी भी भारतीय भाषा या हिंग्लिश में लिखें, या कोई नमूना चुनें। क्षेत्रीय कीबोर्ड की ज़रूरत नहीं।"),
        ("3", "सुरक्षित मार्गदर्शन पाएं", "पहले आपातकाल जांच, फिर सही ओपीडी, देखभाल सुझाव, पीएम-जय जानकारी और प्रिंट करने योग्य सारांश।"),
    ],
    "why_title": "अनुमान नहीं, सुरक्षा के लिए बना",
    "why": [
        ("shield", "आपातकाल सबसे पहले", "किसी भी सामान्य सलाह से पहले 12 गंभीर चेतावनी पैटर्न और कीवर्ड नियम जांचे जाते हैं; 108 / 112 एक टैप पर।"),
        ("target", "संदेह हो तो रुकता है", "मिलान कमज़ोर हो तो आरोग्य-दिशा साफ़ बताता है और अनुमान लगाने के बजाय जनरल मेडिसिन भेजता है।"),
        ("search", "पूरी तरह जांचने योग्य", "एक एम्बेडिंग मॉडल, एक एपीआई कॉल स्थान, साधारण कोसाइन गणित। कोई टेक्स्ट जनरेट नहीं होता।"),
        ("wifi", "ऑफ़लाइन भी चलता है", "सारा ज्ञान पहले से एम्बेड है, इसलिए ग्रामीण पीएचसी में बिना एपीआई के भी पोर्टल चलता है।"),
    ],
    "step1": "मरीज़ विवरण", "step2": "लक्षण", "step3": "ओपीडी मार्गदर्शन",
    "p_title": "कौन अस्वस्थ है?",
    "p_sub": "जिस व्यक्ति को इलाज चाहिए उसका विवरण भरें। इससे उम्र-आधारित सरल नियम लागू होते हैं और आपका सारांश तैयार होता है।",
    "p_name": "पूरा नाम", "p_name_ph": "उदा. सुनीता देवी",
    "p_age": "उम्र (वर्ष)", "p_state": "राज्य / केंद्रशासित प्रदेश", "p_state_ph": "राज्य चुनें",
    "p_city": "ज़िला / शहर", "p_city_ph": "उदा. पुणे",
    "p_consent": "मैं समझता/समझती हूं कि आरोग्य-दिशा केवल मार्गदर्शन देता है, यह निदान या चिकित्सा सलाह नहीं है।",
    "p_privacy": "🔒 निजता सुरक्षित: ये विवरण केवल इसी ब्राउज़र सत्र में रहते हैं, कभी सहेजे नहीं जाते और एआई मॉडल को नहीं भेजे जाते। केवल लक्षण का टेक्स्ट एम्बेड होता है।",
    "p_continue": "लक्षण पर आगे बढ़ें →",
    "p_guest": "छोड़ें, अतिथि के रूप में आज़माएं",
    "p_err_name": "कृपया मरीज़ का नाम भरें।",
    "p_err_age": "कृपया मरीज़ की उम्र भरें।",
    "p_err_consent": "आगे बढ़ने के लिए कृपया पुष्टि बॉक्स पर टिक करें।",
    "p_edit": "विवरण बदलें", "p_guest_chip": "अतिथि सत्र",
    "greet": "नमस्ते {name}, बताइए क्या परेशानी है।",
    "greet_guest": "बताइए क्या परेशानी है।",
    "years": "वर्ष",
    "age_child": "उम्र नियम लागू: 14 वर्ष से कम उम्र के मरीज़ आमतौर पर पहले बाल रोग ओपीडी में देखे जाते हैं। लक्षण मिलान: {opd}।",
    "age_adult_peds": "उम्र नियम लागू: बाल रोग ओपीडी बच्चों के लिए है, इसलिए वयस्क मरीज़ को जनरल मेडिसिन भेजा गया। लक्षण मिलान: {opd}।",
    "age_senior": "वरिष्ठ नागरिक (60+): पंजीकरण काउंटर पर वरिष्ठ नागरिक कतार के बारे में पूछें, जहां उपलब्ध हो।",
    "summary_title": "अस्पताल जाने से पहले का सारांश",
    "summary_note": "इसे अस्पताल के पंजीकरण काउंटर पर दिखाएं। यह केवल मार्गदर्शन है, मेडिकल रिकॉर्ड या पर्ची नहीं।",
    "summary_dl": "सारांश डाउनलोड करें (.txt)",
    "summary_patient": "मरीज़", "summary_location": "स्थान", "summary_date": "तैयार किया",
    "summary_symptoms": "बताए गए लक्षण", "summary_opd": "सुझाई गई ओपीडी", "summary_alert": "आपातकालीन चेतावनी",
    "about_title": "आरोग्य-दिशा के बारे में",
    "f_col1": "आरोग्य-दिशा", "f_col2": "आपातकालीन नंबर", "f_col3": "तकनीक",
    "f_tagline": "नागरिकों और अस्पताल ओपीडी के बीच एक बहुभाषी सेतु।",
    "f_tech": "भारतजेन Param 2 एम्बेडिंग (1.4B) · कोसाइन रिट्रीवल · Streamlit",
})

STATES_UTS = [
    "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh", "Goa", "Gujarat", "Haryana",
    "Himachal Pradesh", "Jharkhand", "Karnataka", "Kerala", "Madhya Pradesh", "Maharashtra", "Manipur",
    "Meghalaya", "Mizoram", "Nagaland", "Odisha", "Punjab", "Rajasthan", "Sikkim", "Tamil Nadu", "Telangana",
    "Tripura", "Uttar Pradesh", "Uttarakhand", "West Bengal", "Andaman and Nicobar Islands", "Chandigarh",
    "Dadra and Nagar Haveli and Daman and Diu", "Delhi", "Jammu and Kashmir", "Ladakh", "Lakshadweep", "Puducherry",
]

# Deterministic age rules (pure metadata filtering; no model involved)
PAEDIATRIC_MAX_AGE = 14
SENIOR_MIN_AGE = 60
PAEDIATRIC_EXEMPT_OPDS = {"opd_pediatrics", "opd_dental", "opd_ophthalmology", "opd_ent", "opd_orthopedics"}
ADULT_AGE = 18


CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&family=Noto+Sans+Devanagari:wght@400;600;700&family=Noto+Sans+Tamil:wght@400;600;700&family=Noto+Sans+Bengali:wght@400;600;700&family=Noto+Sans+Telugu:wght@400;600;700&family=Noto+Sans+Gujarati:wght@400;600;700&family=Noto+Sans+Kannada:wght@400;600;700&family=Noto+Sans+Malayalam:wght@400;600;700&display=swap');

.stApp {{
  background: {CANVAS};
  font-family: {BODY_FONT};
}}
html, body, .stMarkdown, p, li, label, input, textarea, button, td, th {{
  font-family: {BODY_FONT} !important;
  color: {TEXT_BODY};
}}
#MainMenu, footer, header[data-testid="stHeader"] {{ visibility: hidden; height: 0; }}
.block-container {{ padding-top: 1.1rem; padding-bottom: 2.2rem; max-width: 1200px; }}

/* Sticky-style Top Navigation Bar */
.nav-shell {{
  background: {SURFACE};
  border: 1px solid {BORDER};
  border-radius: 16px;
  padding: 14px 20px;
  box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
}}
.nav-brand {{
  display: flex;
  align-items: center;
  gap: 13px;
}}
.nav-title {{
  font-size: 1.32rem;
  font-weight: 800;
  color: {TEXT_MAIN};
  letter-spacing: -0.02em;
  line-height: 1.2;
}}
.nav-title span {{
  color: {PRIMARY};
  font-weight: 700;
}}
.nav-sub {{
  font-size: 0.86rem;
  color: {TEXT_MUTED};
  margin-top: 2px;
}}
.status-pill {{
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 6px 12px;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 600;
  background: {MINT_SOFT};
  color: #0F766E;
  border: 1px solid #99F6E4;
  white-space: nowrap;
}}
.status-pill.offline {{
  background: #FFFBEB;
  color: #B45309;
  border-color: #FDE68A;
}}
.status-dot {{
  width: 8px;
  height: 8px;
  border-radius: 999px;
  background: {MINT};
  box-shadow: 0 0 0 3px rgba(13, 148, 136, 0.18);
}}
.status-pill.offline .status-dot {{
  background: #D97706;
  box-shadow: 0 0 0 3px rgba(217, 119, 6, 0.18);
}}

/* Segmented Language Toggle (st.radio styling) */
div[data-testid="stRadio"] {{
  background: {SURFACE};
  border: 1px solid {BORDER};
  border-radius: 14px;
  padding: 8px 12px;
  box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
}}
div[data-testid="stRadio"] > label {{
  font-size: 0.74rem !important;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: {TEXT_MUTED} !important;
  font-weight: 700 !important;
  margin-bottom: 4px !important;
}}
div[data-testid="stRadio"] div[role="radiogroup"] {{
  background: #F1F5F9;
  padding: 3px;
  border-radius: 10px;
  display: flex;
  gap: 4px;
}}
div[data-testid="stRadio"] div[role="radiogroup"] label {{
  flex: 1;
  justify-content: center;
  padding: 5px 10px !important;
  border-radius: 8px !important;
  margin: 0 !important;
  font-size: 0.86rem !important;
  font-weight: 600 !important;
  color: {TEXT_MUTED} !important;
  transition: all 0.15s ease;
}}
div[data-testid="stRadio"] div[role="radiogroup"] label[data-checked="true"],
div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {{
  background: {PRIMARY} !important;
  color: #FFFFFF !important;
  box-shadow: 0 2px 6px rgba(15, 76, 129, 0.25);
}}
div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) p {{
  color: #FFFFFF !important;
}}
div[data-testid="stRadio"] div[role="radiogroup"] label > div:first-child {{
  display: none !important;
}}

/* 3-Card Trust / Value Strip */
.trust-strip {{
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
  margin: 12px 0 14px 0;
}}
.trust-card {{
  background: {SURFACE};
  border: 1px solid {BORDER};
  border-radius: 12px;
  padding: 12px 15px;
  box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
  display: flex;
  align-items: flex-start;
  gap: 11px;
}}
.trust-icon {{
  width: 34px;
  height: 34px;
  border-radius: 9px;
  background: #EFF6FF;
  color: {PRIMARY};
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 1.05rem;
  flex-shrink: 0;
}}
.trust-card.mint .trust-icon {{
  background: {MINT_SOFT};
  color: {MINT};
}}
.trust-title {{
  font-size: 0.88rem;
  font-weight: 700;
  color: {TEXT_MAIN};
  line-height: 1.25;
}}
.trust-desc {{
  font-size: 0.78rem;
  color: {TEXT_MUTED};
  margin-top: 2px;
  line-height: 1.35;
}}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {{
  gap: 8px;
  background: {SURFACE};
  padding: 6px;
  border-radius: 12px;
  border: 1px solid {BORDER};
  box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
}}
.stTabs [data-baseweb="tab"] {{
  font-size: 0.94rem !important;
  font-weight: 600 !important;
  color: {TEXT_MUTED} !important;
  border-radius: 9px !important;
  padding: 8px 16px !important;
  border-bottom: none !important;
}}
.stTabs [data-baseweb="tab"] p {{
  color: inherit !important;
  margin: 0 !important;
}}
.stTabs [aria-selected="true"],
.stTabs [aria-selected="true"] *,
.stTabs [aria-selected="true"] p {{
  background: {PRIMARY} !important;
  color: #FFFFFF !important;
}}
.stTabs [data-baseweb="tab-highlight"] {{
  display: none !important;
}}

/* Hide radio circle dot if radio fallback is used */
div[data-testid="stRadio"] [data-baseweb="radio"] > div:first-child {{
  display: none !important;
}}
/* Segmented Control container */
div[data-testid="stSegmentedControl"] {{
  background: {SURFACE};
  border: 1px solid {BORDER};
  border-radius: 14px;
  padding: 8px 12px;
  box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
}}

/* Primary & Secondary Chip Buttons */
div.stButton > button[kind="primary"],
div.stButton > button[data-testid="stBaseButton-primary"] {{
  background: {PRIMARY} !important;
  color: #FFFFFF !important;
  border: 1px solid {PRIMARY} !important;
  border-radius: 10px !important;
  font-weight: 600 !important;
  font-size: 0.95rem !important;
  padding: 0.55rem 1.35rem !important;
  min-height: 2.85rem !important;
  box-shadow: 0 4px 12px rgba(15, 76, 129, 0.20) !important;
  transition: all 0.16s ease !important;
}}
div.stButton > button[kind="primary"] *,
div.stButton > button[data-testid="stBaseButton-primary"] * {{
  color: #FFFFFF !important;
}}
div.stButton > button[kind="primary"]:hover,
div.stButton > button[data-testid="stBaseButton-primary"]:hover {{
  background: {PRIMARY_DARK} !important;
  border-color: {PRIMARY_DARK} !important;
  transform: translateY(-1px);
  box-shadow: 0 6px 16px rgba(10, 54, 92, 0.28) !important;
}}

div.stButton > button[kind="secondary"],
div.stButton > button[data-testid="stBaseButton-secondary"] {{
  background: {SURFACE} !important;
  color: {TEXT_MAIN} !important;
  border: 1px solid {BORDER} !important;
  border-radius: 999px !important;
  font-size: 0.85rem !important;
  font-weight: 500 !important;
  padding: 0.35rem 0.95rem !important;
  min-height: 2.45rem !important;
  box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04) !important;
  transition: all 0.16s ease !important;
}}
div.stButton > button[kind="secondary"]:hover,
div.stButton > button[data-testid="stBaseButton-secondary"]:hover {{
  border-color: {MINT} !important;
  background: {MINT_SOFT} !important;
  color: {PRIMARY} !important;
  transform: translateY(-1px);
  box-shadow: 0 4px 12px rgba(13, 148, 136, 0.14) !important;
}}

/* Inputs */
div[data-testid="stTextArea"] textarea,
div[data-testid="stTextInput"] input {{
  background: {SURFACE} !important;
  border: 1px solid #CBD5E1 !important;
  border-radius: 12px !important;
  color: {TEXT_MAIN} !important;
  font-size: 0.98rem !important;
}}
div[data-testid="stTextArea"] textarea:focus,
div[data-testid="stTextInput"] input:focus {{
  border-color: {PRIMARY} !important;
  box-shadow: 0 0 0 3px rgba(15, 76, 129, 0.12) !important;
}}

/* Language Legend Strip */
.lang-legend {{
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin: 4px 0 10px 0;
}}
.lang-tag {{
  display: inline-block;
  padding: 2px 9px;
  border-radius: 999px;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.04em;
  background: #EFF6FF;
  color: {PRIMARY};
  border: 1px solid #BFDBFE;
}}

/* Elevated Clinical Cards */
.card {{
  background: {SURFACE};
  border: 1px solid {BORDER};
  border-radius: 14px;
  padding: 18px 20px;
  margin: 12px 0;
  box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
}}
.card h3 {{
  margin: 0 0 6px 0;
  font-size: 1.15rem;
  font-weight: 700;
  color: {TEXT_MAIN};
}}
.muted {{ color: {TEXT_MUTED}; font-size: 0.9rem; }}

/* Digital OPD Consultation Card */
.opd-card {{
  background: {SURFACE};
  border: 1px solid {BORDER};
  border-top: 4px solid {PRIMARY};
  border-radius: 16px;
  padding: 20px 22px;
  margin: 12px 0;
  box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
}}
.opd-grid {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 18px;
  flex-wrap: wrap;
}}
.opd-eyebrow {{
  font-size: 0.76rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.07em;
  color: {MINT};
  margin-bottom: 4px;
}}
.opd-name-primary {{
  font-size: 1.48rem;
  font-weight: 800;
  color: {PRIMARY};
  line-height: 1.25;
}}
.opd-name-secondary {{
  font-size: 1.02rem;
  font-weight: 500;
  color: {TEXT_MUTED};
  margin-top: 3px;
}}
.conf-ring-wrap {{
  display: flex;
  align-items: center;
  gap: 12px;
  background: #F8FAFC;
  border: 1px solid {BORDER};
  border-radius: 12px;
  padding: 10px 14px;
}}
.conf-bar-track {{
  width: 100%;
  height: 8px;
  border-radius: 999px;
  background: #E2E8F0;
  overflow: hidden;
  margin-top: 12px;
}}
.conf-bar-fill {{
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, {PRIMARY}, {MINT});
}}
.diff-callout {{
  margin-top: 12px;
  padding: 9px 13px;
  border-radius: 10px;
  background: #FFFBEB;
  border: 1px solid #FDE68A;
  color: #92400E;
  font-size: 0.86rem;
  font-weight: 600;
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}}

/* Emergency Triage Banner */
.emergency {{
  background: #FEF2F2;
  color: #7F1D1D;
  border: 1px solid #FECACA;
  border-left: 6px solid #DC2626;
  border-radius: 14px;
  padding: 18px 20px;
  margin: 12px 0;
  box-shadow: 0 4px 16px rgba(220, 38, 38, 0.08);
}}
.emergency h2 {{
  color: #B91C1C;
  font-size: 1.18rem;
  font-weight: 800;
  margin: 0 0 8px 0;
}}
.emergency p, .emergency li {{
  color: #7F1D1D;
  font-size: 0.96rem;
}}
.emergency-actions {{
  display: flex;
  gap: 10px;
  flex-wrap: wrap;
  margin-top: 12px;
}}
.em-btn {{
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 8px 15px;
  border-radius: 9px;
  background: #DC2626;
  color: #FFFFFF !important;
  font-weight: 700;
  font-size: 0.88rem;
  text-decoration: none !important;
  box-shadow: 0 2px 8px rgba(220, 38, 38, 0.25);
}}
.em-btn-alt {{
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 8px 15px;
  border-radius: 9px;
  background: #FFFFFF;
  color: #B91C1C !important;
  border: 1px solid #FCA5A5;
  font-weight: 700;
  font-size: 0.88rem;
  text-decoration: none !important;
}}

/* Advisory & Notices */
.advisory {{
  background: #FFFBEB;
  border: 1px solid #FDE68A;
  border-left: 6px solid #D97706;
  border-radius: 14px;
  padding: 16px 18px;
  margin: 12px 0;
}}
.advisory h3 {{ color: #92400E; margin: 0 0 4px 0; font-size: 1.08rem; font-weight: 700; }}
.notice {{
  background: {SURFACE};
  border: 1px solid {BORDER};
  border-radius: 10px;
  padding: 8px 13px;
  font-size: 0.86rem;
  color: {TEXT_MUTED};
  margin: 8px 0;
}}

/* Badges & Checklists */
.badge {{
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 0.75rem;
  font-weight: 700;
  letter-spacing: 0.02em;
  margin: 3px 6px 3px 0;
  border: 1px solid transparent;
}}
.b-verified {{ background: #ECFDF5; color: #047857; border-color: #A7F3D0; }}
.b-draft {{ background: #FFF7ED; color: #9A3412; border-color: #FED7AA; }}
.b-pmjay {{ background: #EFF6FF; color: {PRIMARY}; border-color: #BFDBFE; }}
.b-jan {{ background: {MINT_SOFT}; color: #0F766E; border-color: #99F6E4; }}
.b-opd {{ background: #F1F5F9; color: #334155; border-color: #CBD5E1; }}
.b-urgent {{ background: #FEF2F2; color: #B91C1C; border-color: #FECACA; }}
.b-mode {{ background: #F1F5F9; color: {TEXT_MAIN}; border-color: #CBD5E1; }}

.checklist-grid {{
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
  margin: 12px 0;
}}
.panel-do {{
  background: #F0FDF4;
  border: 1px solid #BBF7D0;
  border-radius: 10px;
  padding: 12px 14px;
}}
.panel-do h4 {{ margin: 0 0 6px 0; font-size: 0.88rem; color: #15803D; font-weight: 700; }}
.panel-dont {{
  background: #FFF1F2;
  border: 1px solid #FECDD3;
  border-radius: 10px;
  padding: 12px 14px;
}}
.panel-dont h4 {{ margin: 0 0 6px 0; font-size: 0.88rem; color: #BE123C; font-weight: 700; }}
.panel-do ul, .panel-dont ul {{ margin: 0; padding-left: 18px; font-size: 0.9rem; }}
.panel-do li, .panel-dont li {{ margin-bottom: 4px; color: {TEXT_BODY}; }}

/* Lab Decoder Specialist Callout */
.explain {{ font-size: 1.16rem; line-height: 1.65; color: {TEXT_MAIN}; margin-top: 10px; }}
.specialist-box {{
  margin-top: 14px;
  padding: 13px 16px;
  border-radius: 12px;
  background: {MINT_SOFT};
  border: 1px solid #99F6E4;
  border-left: 5px solid {MINT};
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}}
.specialist-label {{
  font-size: 0.76rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #0F766E;
}}
.specialist-name {{
  font-size: 1.12rem;
  font-weight: 800;
  color: {PRIMARY};
}}

/* Footer */
.gov-footer {{
  margin-top: 28px;
  padding: 15px 18px;
  background: {SURFACE};
  border: 1px solid {BORDER};
  border-top: 3px solid {PRIMARY};
  border-radius: 12px;
  font-size: 0.86rem;
  color: {TEXT_MUTED};
}}

@media (max-width: 768px) {{
  .trust-strip {{ grid-template-columns: 1fr; }}
  .checklist-grid {{ grid-template-columns: 1fr; }}
  .nav-title {{ font-size: 1.12rem; }}
  .opd-name-primary {{ font-size: 1.24rem; }}
}}

/* ===================== Website layer ===================== */
.block-container {{ padding-top: 0.4rem; }}
div[data-testid="stAppViewBlockContainer"] {{ padding-top: 0.4rem; }}
.tricolor-line {{ height: 3px; border-radius: 2px; margin-bottom: 10px;
  background: linear-gradient(90deg, #FF671F 0 33.3%, #FFFFFF 33.3% 66.6%, #046A38 66.6% 100%);
  box-shadow: 0 0 0 1px {BORDER} inset; }}
.topbar {{ display:flex; align-items:center; justify-content:space-between; gap:14px; flex-wrap:wrap;
  background: rgba(255,255,255,0.92); backdrop-filter: blur(8px);
  border:1px solid {BORDER}; border-radius:16px; padding:12px 18px;
  box-shadow: 0 6px 24px rgba(15,23,42,0.06); }}
.topbar .nav-title {{ font-size:1.25rem; }}
.emergency-chip {{ display:inline-flex; align-items:center; gap:6px; padding:6px 12px; border-radius:999px;
  background:#FEF2F2; color:#B91C1C !important; border:1px solid #FECACA; font-weight:700; font-size:0.8rem;
  text-decoration:none !important; white-space:nowrap; }}
.nav-row {{ margin: 10px 0 6px 0; }}
div[data-testid="stSegmentedControl"] button {{ font-weight:600 !important; }}

/* Hero */
.hero {{ position:relative; overflow:hidden; border-radius:24px; padding:44px 44px 40px 44px; margin:8px 0 18px 0;
  background: radial-gradient(1200px 400px at 85% -10%, rgba(13,148,136,0.35), transparent 60%),
              linear-gradient(135deg, {PRIMARY_DARK} 0%, {PRIMARY} 55%, #11698E 100%);
  color:#fff; box-shadow: 0 18px 48px rgba(10,54,92,0.28); }}
.hero-grid {{ display:grid; grid-template-columns: 1.35fr 1fr; gap:34px; align-items:center; }}
.hero-eyebrow {{ display:inline-block; font-size:0.76rem; font-weight:700; letter-spacing:0.08em; text-transform:uppercase;
  background:rgba(255,255,255,0.12); border:1px solid rgba(255,255,255,0.25); padding:5px 12px; border-radius:999px; color:#E0F2FE; }}
.hero h1 {{ color:#fff !important; font-size:2.6rem; line-height:1.15; font-weight:800; letter-spacing:-0.03em; margin:16px 0 14px 0; }}
.hero p.lead {{ color:#DBEAFE !important; font-size:1.08rem; line-height:1.65; margin:0; max-width:620px; }}
.hero-card {{ background:rgba(255,255,255,0.97); color:{TEXT_MAIN}; border-radius:18px; padding:18px 20px;
  box-shadow: 0 16px 40px rgba(2,6,23,0.25); }}
.hero-card .q {{ background:#F1F5F9; border-radius:12px; padding:10px 12px; font-size:0.95rem; color:{TEXT_BODY}; }}
.hero-card .lbl {{ font-size:0.7rem; font-weight:700; letter-spacing:0.07em; text-transform:uppercase; color:{TEXT_MUTED}; margin:12px 0 4px 0; }}
.hero-card .opd {{ font-size:1.2rem; font-weight:800; color:{PRIMARY}; }}
.hero-card .bar {{ height:7px; border-radius:999px; background:#E2E8F0; overflow:hidden; margin-top:8px; }}
.hero-card .bar > div {{ height:100%; background:linear-gradient(90deg,{PRIMARY},{MINT}); }}

/* Stats */
.stats {{ display:grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap:14px; margin: 0 0 26px 0; }}
.stat {{ background:{SURFACE}; border:1px solid {BORDER}; border-radius:16px; padding:18px 18px;
  box-shadow: 0 4px 16px rgba(15,23,42,0.04); }}
.stat .num {{ font-size:2rem; font-weight:800; color:{PRIMARY}; letter-spacing:-0.02em; line-height:1.1; }}
.stat .cap {{ font-size:0.84rem; color:{TEXT_MUTED}; margin-top:6px; line-height:1.4; }}

/* Sections */
.section-title {{ font-size:1.55rem; font-weight:800; color:{TEXT_MAIN}; letter-spacing:-0.02em; margin: 10px 0 14px 0; }}
.steps {{ display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap:14px; margin-bottom: 26px; }}
.step-card {{ background:{SURFACE}; border:1px solid {BORDER}; border-radius:16px; padding:20px; box-shadow:0 4px 16px rgba(15,23,42,0.04); }}
.step-num {{ width:34px; height:34px; border-radius:10px; display:flex; align-items:center; justify-content:center;
  background:linear-gradient(135deg,{PRIMARY},{MINT}); color:#fff; font-weight:800; margin-bottom:10px; }}
.step-card h4 {{ margin:0 0 6px 0; font-size:1.05rem; color:{TEXT_MAIN}; }}
.step-card p {{ margin:0; font-size:0.92rem; color:{TEXT_MUTED}; line-height:1.55; }}
.why {{ display:grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap:14px; margin-bottom: 10px; }}
.why-card {{ background:{SURFACE}; border:1px solid {BORDER}; border-radius:16px; padding:18px; }}
.why-card .ico {{ font-size:1.4rem; }}
.why-card h4 {{ margin:8px 0 4px 0; font-size:1rem; color:{TEXT_MAIN}; }}
.why-card p {{ margin:0; font-size:0.88rem; color:{TEXT_MUTED}; line-height:1.5; }}

/* Stepper + patient */
.stepper {{ display:flex; gap:10px; margin: 6px 0 14px 0; flex-wrap:wrap; }}
.stp {{ flex:1; min-width:150px; display:flex; align-items:center; gap:10px; padding:10px 14px; border-radius:12px;
  background:{SURFACE}; border:1px solid {BORDER}; color:{TEXT_MUTED}; font-weight:600; font-size:0.9rem; }}
.stp .dot {{ width:26px; height:26px; border-radius:999px; display:flex; align-items:center; justify-content:center;
  background:#E2E8F0; color:{TEXT_MUTED}; font-weight:800; font-size:0.85rem; }}
.stp.active {{ border-color:{PRIMARY}; color:{PRIMARY}; box-shadow:0 0 0 3px rgba(15,76,129,0.10); }}
.stp.active .dot {{ background:{PRIMARY}; color:#fff; }}
.stp.done {{ color:#0F766E; border-color:#99F6E4; background:{MINT_SOFT}; }}
.stp.done .dot {{ background:{MINT}; color:#fff; }}
.form-head h2 {{ font-size:1.4rem; font-weight:800; color:{TEXT_MAIN}; margin:0 0 4px 0; }}
.form-head p {{ color:{TEXT_MUTED}; margin:0 0 6px 0; }}
div[data-testid="stForm"] {{ background:{SURFACE}; border:1px solid {BORDER} !important; border-radius:18px !important;
  padding: 22px 24px !important; box-shadow:0 8px 28px rgba(15,23,42,0.06); }}
div[data-testid="stForm"] button[kind="primaryFormSubmit"], div[data-testid="stForm"] button[data-testid="stBaseButton-primaryFormSubmit"] {{
  background:{PRIMARY} !important; color:#fff !important; border-radius:10px !important; font-weight:700 !important;
  min-height:2.85rem; padding:0.5rem 1.4rem !important; border:1px solid {PRIMARY} !important; }}
div[data-testid="stForm"] button[kind="primaryFormSubmit"] *, div[data-testid="stForm"] button[data-testid="stBaseButton-primaryFormSubmit"] * {{ color:#fff !important; }}
div[data-testid="stNumberInput"] input, div[data-baseweb="select"] > div {{ border-radius:12px !important; }}
.privacy {{ background:#F0F9FF; border:1px solid #BAE6FD; color:#075985; border-radius:12px; padding:10px 14px; font-size:0.88rem; margin-top:4px; }}
.patient-bar {{ display:flex; align-items:center; gap:14px; flex-wrap:wrap; background:{SURFACE}; border:1px solid {BORDER};
  border-radius:14px; padding:12px 16px; box-shadow:0 4px 16px rgba(15,23,42,0.04); }}
.avatar {{ width:42px; height:42px; border-radius:999px; display:flex; align-items:center; justify-content:center;
  background:linear-gradient(135deg,{PRIMARY},{MINT}); color:#fff; font-weight:800; font-size:1.05rem; flex-shrink:0; }}
.pb-name {{ font-weight:800; color:{TEXT_MAIN}; font-size:1.02rem; }}
.pb-meta {{ color:{TEXT_MUTED}; font-size:0.86rem; }}
.greet {{ font-size:1.35rem; font-weight:800; color:{TEXT_MAIN}; margin: 16px 0 4px 0; letter-spacing:-0.01em; }}
.rule-note {{ margin-top:12px; padding:9px 13px; border-radius:10px; background:#EFF6FF; border:1px solid #BFDBFE;
  color:#1E3A8A; font-size:0.86rem; font-weight:600; }}
.summary {{ background:{SURFACE}; border:1px dashed #94A3B8; border-radius:16px; padding:18px 20px; margin:14px 0; }}
.summary h3 {{ margin:0 0 2px 0; font-size:1.08rem; color:{TEXT_MAIN}; }}
.summary table {{ width:100%; border-collapse:collapse; margin-top:10px; font-size:0.92rem; }}
.summary td {{ padding:7px 4px; border-bottom:1px solid #EEF2F6; vertical-align:top; }}
.summary td:first-child {{ color:{TEXT_MUTED}; width:34%; font-weight:600; }}
.page-head h2 {{ font-size:1.7rem; font-weight:800; color:{TEXT_MAIN}; letter-spacing:-0.02em; margin:8px 0 2px 0; }}
.page-head p {{ color:{TEXT_MUTED}; margin:0 0 10px 0; font-size:1rem; }}

/* Site footer */
.site-footer {{ margin-top:34px; background:{PRIMARY_DARK}; color:#CBD5E1; border-radius:20px; padding:26px 28px 18px 28px; }}
.site-footer .cols {{ display:grid; grid-template-columns: 1.4fr 1fr 1fr; gap:24px; }}
.site-footer h5 {{ color:#FFFFFF; font-size:0.95rem; margin:0 0 8px 0; font-weight:700; }}
.site-footer p, .site-footer li {{ color:#CBD5E1 !important; font-size:0.86rem; line-height:1.6; margin:0; }}
.site-footer ul {{ list-style:none; padding:0; margin:0; }}
.site-footer a {{ color:#FFFFFF !important; text-decoration:none; font-weight:700; }}
.site-footer .legal {{ border-top:1px solid rgba(255,255,255,0.15); margin-top:18px; padding-top:12px; font-size:0.8rem; color:#94A3B8 !important; }}
.site-footer .legal b {{ color:#E2E8F0; }}

@media (max-width: 900px) {{
  .hero-grid {{ grid-template-columns: 1fr; }}
  .hero {{ padding:28px 22px; }}
  .hero h1 {{ font-size:1.9rem; }}
  .stats, .why {{ grid-template-columns: repeat(2, minmax(0,1fr)); }}
  .steps, .site-footer .cols {{ grid-template-columns: 1fr; }}
}}
/* ===================== Typography + responsive layer (last, so it wins) ===================== */
/* Keep Streamlit's icon font intact (a global font override turns icons into overlapping words like "arrow_right") */
[data-testid="stIconMaterial"], span[class*="material-symbols"], .material-icons, .material-symbols-rounded {{
  font-family: 'Material Symbols Rounded', 'Material Icons' !important; }}
h1, h2, h3, h4, h5, .nav-title, .section-title, .page-head h2, .hero h1, .opd-name-primary, .stat .num,
.greet, .form-head h2, .specialist-name, .pb-name, [data-testid="stMetricValue"] {{
  font-family: {HEAD_FONT} !important; }}
html {{ -webkit-text-size-adjust: 100%; text-rendering: optimizeLegibility; -webkit-font-smoothing: antialiased; }}
.stApp p, .stApp li, .stMarkdown {{ font-size: clamp(0.95rem, 0.9rem + 0.2vw, 1.05rem); line-height: 1.65; }}

/* Fill the screen: fluid container instead of a narrow fixed column */
.block-container, div[data-testid="stMainBlockContainer"], div[data-testid="stAppViewBlockContainer"] {{
  max-width: 1440px !important; width: 100% !important;
  padding-left: clamp(0.75rem, 3vw, 2.75rem) !important; padding-right: clamp(0.75rem, 3vw, 2.75rem) !important;
  padding-top: 0.5rem !important; }}

/* Fluid type scale: shrinks smoothly from laptop to phone */
.hero h1 {{ font-size: clamp(1.75rem, 1.1rem + 2.6vw, 3.1rem) !important; line-height: 1.12 !important; }}
.hero p.lead {{ font-size: clamp(0.98rem, 0.92rem + 0.3vw, 1.15rem) !important; }}
.section-title {{ font-size: clamp(1.25rem, 1rem + 1vw, 1.8rem) !important; }}
.page-head h2 {{ font-size: clamp(1.35rem, 1.05rem + 1.2vw, 2rem) !important; }}
.opd-name-primary {{ font-size: clamp(1.2rem, 1rem + 0.9vw, 1.6rem) !important; }}
.stat .num {{ font-size: clamp(1.5rem, 1.2rem + 1.2vw, 2.25rem) !important; }}
.nav-title {{ font-size: clamp(1.02rem, 0.9rem + 0.5vw, 1.3rem) !important; }}
.greet {{ font-size: clamp(1.1rem, 0.95rem + 0.7vw, 1.45rem) !important; }}
[data-testid="stMetricValue"] {{ font-size: clamp(1.3rem, 1rem + 1vw, 2rem) !important; }}

/* No overlap: long words wrap, buttons grow with their text, rows wrap instead of squeezing */
.card, .opd-card, .hero, .hero-card, .stat, .step-card, .why-card, .summary, .patient-bar, .topbar,
.emergency, .advisory, .notice, .specialist-box, .site-footer {{ overflow-wrap: anywhere; word-break: normal; min-width: 0; }}
.badge {{ white-space: normal; line-height: 1.35; max-width: 100%; }}
div.stButton > button, div.stDownloadButton > button, div[data-testid="stFormSubmitButton"] > button {{
  white-space: normal !important; height: auto !important; line-height: 1.3 !important; text-align: center; }}
div.stButton > button p, div.stDownloadButton > button p {{ white-space: normal !important; overflow-wrap: anywhere; }}
div[data-testid="stSegmentedControl"] [role="radiogroup"], div[data-testid="stButtonGroup"] > div {{ flex-wrap: wrap !important; gap: 4px; }}
div[data-testid="stSegmentedControl"] button, div[data-testid="stButtonGroup"] button {{ flex: 1 1 auto; min-width: max-content; }}
div[data-testid="stHorizontalBlock"] {{ flex-wrap: wrap !important; row-gap: 0.6rem; }}
div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"], div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {{
  min-width: min(100%, 220px) !important; }}
.stTabs [data-baseweb="tab-list"] {{ flex-wrap: wrap; }}
.summary table {{ table-layout: fixed; }}
.js-plotly-plot, .plot-container {{ max-width: 100%; }}

@media (max-width: 1100px) {{
  .why {{ grid-template-columns: repeat(2, minmax(0,1fr)) !important; }}
}}
@media (max-width: 760px) {{
  .hero {{ padding: 24px 18px !important; border-radius: 18px !important; }}
  .hero-grid {{ grid-template-columns: 1fr !important; gap: 18px !important; }}
  .stats {{ grid-template-columns: repeat(2, minmax(0,1fr)) !important; }}
  .steps, .site-footer .cols, .checklist-grid, .trust-strip {{ grid-template-columns: 1fr !important; }}
  .topbar {{ padding: 10px 12px !important; }}
  .nav-sub {{ display: none; }}
  .opd-grid {{ flex-direction: column; align-items: flex-start !important; }}
  .conf-ring-wrap {{ width: 100%; }}
  .summary td:first-child {{ width: 40%; }}
  .site-footer {{ padding: 20px 18px 14px 18px !important; }}
}}
@media (max-width: 480px) {{
  .stats, .why {{ grid-template-columns: 1fr !important; }}
  .stp {{ min-width: 100% !important; }}
  .emergency-actions a {{ flex: 1 1 100%; justify-content: center; }}
}}
/* Keyed hero container (Streamlit >= 1.42) */
.st-key-hero {{ border-radius: 24px; padding: clamp(20px, 3.5vw, 44px) !important; margin: 8px 0 10px 0;
  background: radial-gradient(1200px 400px at 85% -10%, rgba(13,148,136,0.35), transparent 60%),
              linear-gradient(135deg, {PRIMARY_DARK} 0%, {PRIMARY} 55%, #11698E 100%);
  box-shadow: 0 18px 48px rgba(10,54,92,0.28); }}
.hero-copy h1 {{ color:#fff !important; font-size: clamp(1.75rem, 1.1rem + 2.6vw, 3.1rem) !important; line-height:1.12 !important;
  font-weight:800; letter-spacing:-0.03em; margin:16px 0 14px 0; font-family: {HEAD_FONT} !important; }}
.hero-copy p.lead {{ color:#DBEAFE !important; font-size: clamp(0.98rem, 0.92rem + 0.3vw, 1.15rem) !important; line-height:1.65; margin:0 0 14px 0; }}
.st-key-hero div.stButton > button[kind="primary"], .st-key-hero div.stButton > button[data-testid="stBaseButton-primary"] {{
  background:#FFFFFF !important; color:{PRIMARY} !important; border-color:#FFFFFF !important; }}
.st-key-hero div.stButton > button[kind="primary"] *, .st-key-hero div.stButton > button[data-testid="stBaseButton-primary"] * {{ color:{PRIMARY} !important; }}
.st-key-hero div.stButton > button[kind="secondary"], .st-key-hero div.stButton > button[data-testid="stBaseButton-secondary"] {{
  background: rgba(255,255,255,0.10) !important; color:#FFFFFF !important; border:1px solid rgba(255,255,255,0.45) !important; border-radius:10px !important; }}
.st-key-hero div.stButton > button[kind="secondary"] *, .st-key-hero div.stButton > button[data-testid="stBaseButton-secondary"] * {{ color:#FFFFFF !important; }}
.st-key-hero iframe {{ background: transparent; }}
.try-head {{ display:flex; align-items:baseline; gap:12px; flex-wrap:wrap; margin: 18px 0 6px 0; }}
.try-title {{ font-family: {HEAD_FONT}; font-weight:800; font-size:1.15rem; color:{TEXT_MAIN}; }}
.cl-kpis {{ display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap:12px; margin:8px 0; }}
@media (max-width: 760px) {{ .cl-kpis {{ grid-template-columns: 1fr; }} }}
/* ===================== v6 premium layer (overrides above) ===================== */
:root {{ --r-lg: 20px; --r-md: 14px; --sh-1: 0 1px 2px rgba(15,23,42,.04), 0 4px 14px rgba(15,23,42,.05);
  --sh-2: 0 2px 6px rgba(15,23,42,.05), 0 18px 44px rgba(15,23,42,.10); }}
.tricolor-line {{ display:none !important; }}
/* header: one white bar holding brand, chips and the language switch */
.st-key-sitehdr {{ background: rgba(255,255,255,.94); backdrop-filter: blur(10px); border:1px solid {BORDER};
  border-radius: var(--r-lg); padding: 10px 16px !important; box-shadow: var(--sh-1); margin-top: 4px; }}
.st-key-sitehdr .topbar {{ background: transparent; border: 0; box-shadow: none; padding: 0; }}
.topbar-right {{ display:flex; gap:8px; align-items:center; flex-wrap:wrap; }}
.st-key-sitehdr [data-testid="stButtonGroup"] {{ justify-content:flex-end; }}
.st-key-sitehdr [data-testid="stButtonGroup"] button,
.st-key-sitehdr div[data-testid="stSegmentedControl"] button {{ min-height: 36px !important; padding: 4px 12px !important;
  border-color: {BORDER} !important; background: {SURFACE} !important; color: {TEXT_MUTED} !important; box-shadow:none !important; }}
.st-key-sitehdr [data-testid="stButtonGroup"] button[kind$="Active"],
.st-key-sitehdr [data-testid="stButtonGroup"] button[aria-checked="true"],
.st-key-sitehdr [data-testid="stButtonGroup"] button[aria-pressed="true"] {{ background: {PRIMARY} !important;
  color: #FFFFFF !important; border-color: {PRIMARY} !important; }}
.st-key-sitehdr [data-testid="stButtonGroup"] button[kind$="Active"] *,
.st-key-sitehdr [data-testid="stButtonGroup"] button[aria-checked="true"] * {{ color:#FFFFFF !important; }}

/* hero */
.st-key-hero {{ position: relative; overflow: hidden; border-radius: 28px;
  padding: clamp(22px, 4vw, 56px) clamp(18px, 4vw, 56px) !important;
  background: radial-gradient(900px 380px at 100% 0%, rgba(45,212,191,.28), transparent 60%),
              radial-gradient(700px 300px at 0% 100%, rgba(56,189,248,.18), transparent 60%),
              linear-gradient(140deg, #082F52 0%, {PRIMARY} 55%, #0E6E8C 100%);
  box-shadow: var(--sh-2); }}
.st-key-hero::after {{ content:""; position:absolute; inset:0; pointer-events:none; opacity:.08;
  background-image: radial-gradient(#fff 1px, transparent 1px); background-size: 22px 22px; }}
.hero-eyebrow {{ background: rgba(255,255,255,.10) !important; border:1px solid rgba(255,255,255,.22) !important;
  color:#CCFBF1 !important; white-space: normal !important; line-height:1.4; }}
.hero-copy h1 {{ margin: 18px 0 14px 0 !important; text-wrap: balance; }}
.hero-copy p.lead {{ max-width: 60ch; }}
ul.trust {{ list-style:none; padding:0; margin: 14px 0 12px 0; display:flex; flex-wrap:wrap; gap: 8px 18px; }}
ul.trust li {{ display:flex; align-items:center; gap:6px; color:#E0F2FE; font-size: .9rem; margin:0; }}
ul.trust li .ic {{ color:#5EEAD4; flex: none; }}
/* product preview card */
.pv-card {{ position:relative; z-index:1; background: rgba(255,255,255,.98); border-radius: 22px; padding: 16px 18px 18px;
  box-shadow: 0 30px 60px rgba(2,6,23,.35); border:1px solid rgba(255,255,255,.6); }}
.pv-top {{ display:flex; align-items:center; gap:6px; font-size:.78rem; color:{TEXT_MUTED}; margin-bottom: 6px; }}
.pv-top span {{ width:9px; height:9px; border-radius:50%; background:#E2E8F0; }}
.pv-top span:nth-child(1) {{ background:#FCA5A5; }} .pv-top span:nth-child(2) {{ background:#FCD34D; }}
.pv-top span:nth-child(3) {{ background:#86EFAC; }}
.pv-top b {{ margin-left: 8px; font-weight: 700; color:{TEXT_BODY}; letter-spacing:.01em; }}
svg.ecg {{ width:100%; height:46px; display:block; margin: 2px 0 8px; }}
svg.ecg path.base {{ fill:none; stroke:#E2E8F0; stroke-width:2; }}
svg.ecg path.live {{ fill:none; stroke:{MINT}; stroke-width:2.2; stroke-linejoin:round; stroke-linecap:round;
  stroke-dasharray: 520; stroke-dashoffset: 520; animation: ecgdraw 2.8s ease-in-out infinite; }}
@keyframes ecgdraw {{ 0% {{ stroke-dashoffset: 520; }} 55% {{ stroke-dashoffset: 0; }} 100% {{ stroke-dashoffset: -520; }} }}
@media (prefers-reduced-motion: reduce) {{ svg.ecg path.live {{ animation: none; stroke-dashoffset: 0; }} }}
.pv-q {{ background:#F1F5F9; border-radius: 14px 14px 14px 4px; padding: 10px 12px; font-size:.92rem; color:{TEXT_BODY};
  margin-bottom: 10px; }}
.pv-step {{ display:flex; gap:10px; align-items:flex-start; padding: 8px 0; border-top: 1px dashed {BORDER}; }}
.pv-dot {{ flex:none; width:22px; height:22px; border-radius:50%; background:{MINT_SOFT}; color:{MINT};
  display:inline-flex; align-items:center; justify-content:center; border:1px solid #99F6E4; }}
.pv-k {{ font-size:.7rem; font-weight:700; letter-spacing:.07em; text-transform:uppercase; color:{TEXT_MUTED}; }}
.pv-v {{ font-size:.95rem; font-weight:700; color:{PRIMARY}; overflow-wrap:anywhere; }}
.pv-bar {{ height:6px; border-radius:999px; background:#E2E8F0; overflow:hidden; margin: 6px 0 10px; }}
.pv-bar > div {{ width: 82%; height:100%; background: linear-gradient(90deg,{PRIMARY},{MINT}); }}
.pv-foot .badge {{ margin-top: 4px; }}

/* language strip */
.lang-strip {{ display:flex; flex-wrap:wrap; align-items:center; gap:8px; margin: 18px 2px 6px; }}
.ls-lbl {{ font-size:.8rem; font-weight:700; color:{TEXT_MUTED}; text-transform:uppercase; letter-spacing:.06em; margin-right:4px; }}
.ls-chip {{ padding: 5px 12px; border-radius: 999px; background:{SURFACE}; border:1px solid {BORDER}; font-size:.92rem;
  color:{TEXT_BODY}; box-shadow: 0 1px 2px rgba(15,23,42,.04); }}

/* try-in-1-tap band */
.st-key-trybar {{ background:{SURFACE}; border:1px solid {BORDER}; border-radius: var(--r-lg); padding: 14px 16px 16px !important;
  box-shadow: var(--sh-1); margin-top: 10px; }}
.try-head {{ margin: 0 0 4px 0 !important; align-items:center !important; }}
.try-ico {{ width:30px; height:30px; border-radius:10px; display:inline-flex; align-items:center; justify-content:center;
  background:#FFF7ED; color:#EA580C; }}
.st-key-trybar div.stButton > button {{ border-radius: 12px !important; min-height: 46px !important; background:{CANVAS} !important;
  border:1px solid {BORDER} !important; color:{TEXT_BODY} !important; font-weight:600 !important; white-space: normal !important;
  line-height:1.25 !important; transition: all .15s ease; }}
.st-key-trybar div.stButton > button:hover {{ border-color:{MINT} !important; background:{MINT_SOFT} !important;
  color:{PRIMARY} !important; transform: translateY(-1px); }}

/* stats panel */
.stats-panel {{ display:grid; grid-template-columns: repeat(4, minmax(0,1fr)); margin: 22px 0 8px; background:{SURFACE};
  border:1px solid {BORDER}; border-radius: var(--r-lg); box-shadow: var(--sh-1); overflow:hidden; }}
.sp-item {{ padding: 20px 22px; border-left: 1px solid {BORDER}; min-width:0; }}
.sp-item:first-child {{ border-left: 0; }}
.sp-item .num {{ font-family:{HEAD_FONT}; font-size: clamp(1.7rem, 1.2rem + 1.4vw, 2.4rem); font-weight:800; line-height:1.1;
  background: linear-gradient(90deg,{PRIMARY},{MINT}); -webkit-background-clip:text; background-clip:text; color: transparent; }}
.sp-item .cap {{ margin-top: 6px; font-size:.86rem; color:{TEXT_MUTED}; line-height:1.45; }}

/* section heads */
.sec-head {{ margin: 44px 0 16px; max-width: 920px; }}
.sec-head h2 {{ font-family:{HEAD_FONT}; font-size: clamp(1.4rem, 1.1rem + 1.1vw, 2rem) !important; font-weight:800;
  letter-spacing:-.02em; color:{TEXT_MAIN}; margin: 6px 0 6px 0 !important; line-height:1.2; text-wrap: balance; }}
.sec-head p {{ margin:0; color:{TEXT_MUTED}; font-size: 1rem; }}
.sec-eyebrow {{ display:inline-block; font-size:.75rem; font-weight:800; letter-spacing:.09em; text-transform:uppercase;
  color:{MINT}; }}

/* differentiator tiles (keyed containers so the button sits inside the card) */
[class*="st-key-feat_"] {{ background:{SURFACE}; border:1px solid {BORDER}; border-radius: var(--r-lg);
  padding: 22px 22px 18px !important; box-shadow: var(--sh-1); height: 100%; transition: box-shadow .2s ease, transform .2s ease; }}
[class*="st-key-feat_"]:hover {{ box-shadow: var(--sh-2); transform: translateY(-2px); }}
.feat-ico {{ width:46px; height:46px; border-radius: 14px; display:flex; align-items:center; justify-content:center;
  background: linear-gradient(135deg, {MINT_SOFT}, #E0F2FE); color:{PRIMARY}; border:1px solid #CCFBF1; }}
.feat h3 {{ font-family:{HEAD_FONT}; font-size: 1.15rem !important; font-weight: 800; color:{TEXT_MAIN}; margin: 14px 0 6px !important;
  line-height:1.3; }}
.feat p {{ color:{TEXT_MUTED}; font-size:.95rem; line-height:1.6; margin: 0 0 10px 0; }}
.feat-proof {{ display:inline-block; font-size:.78rem; font-weight:700; color:{PRIMARY}; background:#EFF6FF;
  border:1px solid #DBEAFE; border-radius: 999px; padding: 3px 10px; }}
[class*="st-key-feat_"] div.stButton > button {{ background: transparent !important; border: 0 !important; box-shadow:none !important;
  padding: 0 !important; min-height: 0 !important; color:{MINT} !important; font-weight: 700 !important; }}
[class*="st-key-feat_"] div.stButton > button:hover {{ color:{PRIMARY} !important; text-decoration: underline; }}

/* how + why */
.steps {{ position: relative; }}
.step-card, .why-card {{ border-radius: var(--r-lg) !important; box-shadow: var(--sh-1) !important; }}
.step-num {{ background: linear-gradient(135deg,{PRIMARY},{MINT}) !important; }}
.why-ico {{ width:40px; height:40px; border-radius:12px; display:flex; align-items:center; justify-content:center;
  background:{MINT_SOFT}; color:{MINT}; border:1px solid #CCFBF1; }}
.why-card h4 {{ margin: 12px 0 4px 0 !important; }}

/* closing CTA band */
.st-key-ctaband {{ margin-top: 40px; border-radius: 24px; padding: clamp(18px,3vw,32px) clamp(18px,3vw,36px) !important;
  background: linear-gradient(120deg, {MINT_SOFT} 0%, #E0F2FE 100%); border:1px solid #BAE6FD; }}
.cta-copy h3 {{ font-family:{HEAD_FONT}; margin:0 0 6px 0 !important; font-size: clamp(1.15rem, 1rem + .7vw, 1.5rem) !important;
  color:{TEXT_MAIN}; font-weight:800; line-height:1.3; }}
.cta-copy p {{ margin:0; color:{TEXT_BODY}; }}

/* responsive */
@media (max-width: 1100px) {{
  .stats-panel {{ grid-template-columns: repeat(2, minmax(0,1fr)); }}
  .sp-item:nth-child(3) {{ border-left: 0; }}
  .sp-item:nth-child(n+3) {{ border-top: 1px solid {BORDER}; }}
}}
@media (max-width: 760px) {{
  .st-key-sitehdr {{ padding: 10px 12px !important; }}
  .st-key-hero {{ border-radius: 22px; }}
  .pv-card {{ margin-top: 6px; }}
  .sec-head {{ margin-top: 32px; }}
  .lang-strip {{ gap: 6px; }} .ls-chip {{ font-size: .85rem; padding: 4px 10px; }}
}}
@media (max-width: 480px) {{
  .sp-item {{ padding: 16px 14px; }}
  .sp-item .cap {{ font-size: .8rem; }}
}}
/* v6 fixes */
.feat h3, .sec-head h2, .cta-copy h3, .hero-copy h1 {{ letter-spacing: -0.01em !important; word-spacing: 0.02em; }}
.st-key-hero div.stButton > button {{ min-height: 2.9rem !important; border-radius: 12px !important; font-size: 0.98rem !important; }}
.st-key-hero div.stButton > button[kind="primary"]:hover {{ background:#F0FDFA !important; }}
[class*="st-key-fbtn_"] {{ margin-top: 2px; }}
[class*="st-key-fbtn_"] div.stButton > button {{ background: transparent !important; border: 0 !important; box-shadow:none !important;
  padding: 4px 0 !important; min-height: 0 !important; color:{MINT} !important; font-weight: 700 !important; font-size: .95rem !important; }}
[class*="st-key-fbtn_"] div.stButton > button * {{ color: inherit !important; font-weight: 700 !important; }}
[class*="st-key-fbtn_"] div.stButton > button:hover {{ color:{PRIMARY} !important; background: transparent !important; transform: translateX(2px); }}
/* inner pages: page banner, composer card, chip samples */
.page-head {{ position: relative; margin: 18px 0 14px; padding: clamp(16px,2.4vw,26px) clamp(16px,2.6vw,28px);
  border-radius: 22px; background: linear-gradient(120deg, #FFFFFF 0%, {MINT_SOFT} 60%, #E0F2FE 100%);
  border: 1px solid #D5EEF0; box-shadow: var(--sh-1); overflow: hidden; }}
.page-head::after {{ content:""; position:absolute; right:-40px; top:-40px; width:180px; height:180px; border-radius:50%;
  background: radial-gradient(circle, rgba(13,148,136,.08), transparent 70%); }}
.page-head h2 {{ margin: 0 0 4px 0 !important; position: relative; z-index: 1; }}
.page-head p {{ margin: 0 !important; max-width: 80ch; position: relative; z-index: 1; color:{TEXT_BODY} !important; }}
[class*="composer"].stVerticalBlock, div[class*="st-key-"][class*="composer"] {{ background:{SURFACE}; border:1px solid {BORDER};
  border-radius: var(--r-lg); padding: 16px 18px 18px !important; box-shadow: var(--sh-1); }}
.composer-lbl {{ font-size:.78rem; font-weight:800; letter-spacing:.07em; text-transform:uppercase; color:{TEXT_MUTED}; margin-bottom: 2px; }}
div[class*="st-key-"][class*="chips"] {{ flex-direction: row !important; flex-wrap: wrap !important; gap: 8px !important; }}
div[class*="st-key-"][class*="chips"] > div {{ width: auto !important; flex: 0 0 auto !important; }}
div[class*="st-key-"][class*="chips"] div.stButton > button {{ min-height: 34px !important; padding: 4px 12px !important;
  font-size: .86rem !important; border-radius: 999px !important; background:{CANVAS} !important; }}
div[class*="st-key-"][class*="chips"] div.stButton > button:hover {{ background:{MINT_SOFT} !important; }}
div[class*="st-key-"][class*="composer"] textarea {{ border-radius: 14px !important; font-size: 1rem !important; }}
/* metrics + charts as cards */
div[data-testid="stMetric"] {{ background:{SURFACE}; border:1px solid {BORDER}; border-radius: 16px; padding: 14px 16px;
  box-shadow: var(--sh-1); }}
div[data-testid="stMetricLabel"] p {{ font-size: .8rem !important; font-weight: 700 !important; color:{TEXT_MUTED} !important;
  text-transform: uppercase; letter-spacing: .05em; }}
div[data-testid="stMetricValue"] {{ font-family:{HEAD_FONT}; font-weight: 800 !important; color:{PRIMARY} !important; }}
div[data-testid="stPlotlyChart"] {{ background:{SURFACE}; border:1px solid {BORDER}; border-radius: 18px; padding: 8px 10px;
  box-shadow: var(--sh-1); overflow: hidden; }}
div[data-testid="stDataFrame"] {{ border-radius: 14px; overflow: hidden; border:1px solid {BORDER}; }}
div[data-testid="stExpander"] details {{ border-radius: 14px !important; border-color:{BORDER} !important; background:{SURFACE}; }}
.notice {{ border-radius: 14px !important; }}
.opd-card, .card, .summary, .emergency, .advisory {{ border-radius: 20px !important; }}
/* ===================== v7: flat, minimal, bright accents (no glass) ===================== */
:root {{ --blue:#2563EB; --coral:#FF6B57; --sun:#FFB020; --green:#16A34A; --teal:#0D9488; --violet:#7C3AED;
  --sh-1: none; --sh-2: 0 1px 2px rgba(15,23,42,.06); }}
.st-key-sitehdr, .topbar {{ backdrop-filter: none !important; background:#FFFFFF !important; box-shadow:none !important; }}
.st-key-sitehdr {{ border:1px solid {BORDER}; border-top: 4px solid var(--blue); border-radius: 16px; }}
.st-key-guide_btn div.stButton > button {{ min-height: 36px !important; padding: 4px 10px !important; border-radius: 10px !important;
  background:#FFF7E6 !important; border:1px solid #FFE1A6 !important; color:#9A5B00 !important; font-weight:700 !important; }}
.st-key-guide_btn div.stButton > button * {{ color:#9A5B00 !important; font-weight:700 !important; }}
/* flat surfaces */
.pv-card, .stats-panel, .st-key-trybar, [class*="st-key-feat_"], .step-card, .why-card, .opd-card, .card, .summary,
div[data-testid="stMetric"], div[data-testid="stPlotlyChart"], div[class*="st-key-"][class*="composer"] {{ box-shadow: none !important; }}
[class*="st-key-feat_"]:hover {{ transform:none; border-color: var(--blue) !important; }}
.st-key-hero {{ background: var(--blue) !important; box-shadow: none !important; }}
.st-key-hero::after {{ display:none !important; }}
.pv-card {{ border: 0 !important; }}
.page-head {{ background:#FFFFFF !important; box-shadow:none !important; border:1px solid {BORDER} !important;
  border-left: 6px solid var(--blue) !important; }}
.page-head::after {{ display:none !important; }}
.st-key-ctaband {{ background: #FFF7E6 !important; border:1px solid #FFE1A6 !important; }}
.feat-ico {{ background: #EFF4FF !important; border: 0 !important; color: var(--blue) !important; }}
.why-ico {{ background: #ECFDF5 !important; border: 0 !important; color: var(--green) !important; }}
.sp-item .num {{ color: var(--blue) !important; background:none !important; -webkit-text-fill-color: initial; }}
.stats-panel .sp-item:nth-child(2) .num {{ color: var(--coral) !important; }}
.stats-panel .sp-item:nth-child(3) .num {{ color: var(--green) !important; }}
.stats-panel .sp-item:nth-child(4) .num {{ color: var(--violet) !important; }}

/* story rail (welcome + about you) */
.story-rail {{ display:flex; gap:10px; flex-wrap:wrap; margin: 6px 0 16px; }}
.sr-step {{ display:flex; align-items:center; gap:8px; padding: 6px 14px 6px 6px; border-radius: 999px; background:#FFFFFF;
  border:1px solid {BORDER}; font-weight:700; font-size:.9rem; color:{TEXT_MUTED}; }}
.sr-step span {{ width:26px; height:26px; border-radius:50%; display:inline-flex; align-items:center; justify-content:center;
  background:#F1F5F9; color:{TEXT_MUTED}; font-size:.8rem; }}
.sr-step.on {{ border-color: var(--blue); color: var(--blue); }} .sr-step.on span {{ background: var(--blue); color:#fff; }}
.sr-step.done {{ color: var(--green); }} .sr-step.done span {{ background:#DCFCE7; color: var(--green); }}

/* welcome story */
svg.art {{ width:100%; height:auto; display:block; }}
.st-key-w_hero {{ padding: clamp(8px, 2vw, 18px) 0 !important; }}
.w-eyebrow {{ display:inline-block; padding: 5px 12px; border-radius: 999px; background:#FFF0EE; color:#C2410C;
  font-weight:800; font-size:.8rem; letter-spacing:.02em; }}
.w-copy h1 {{ font-family:{HEAD_FONT}; font-size: clamp(2rem, 1.3rem + 2.8vw, 3.4rem) !important; line-height:1.08 !important;
  font-weight:800; color:{TEXT_MAIN}; letter-spacing:-0.015em !important; margin: 16px 0 14px !important; text-wrap: balance; }}
.w-copy p {{ font-size: clamp(1rem, .95rem + .3vw, 1.18rem); line-height:1.65; color:{TEXT_BODY}; max-width: 56ch; margin:0 0 8px; }}
.st-key-w_hero div.stButton > button {{ min-height: 3rem !important; border-radius: 12px !important; font-size:1rem !important; }}
.st-key-w_hero div.stButton > button[kind="primary"], .st-key-w_end div.stButton > button[kind="primary"] {{
  background: var(--coral) !important; border-color: var(--coral) !important; box-shadow:none !important; }}
.st-key-w_hero div.stButton > button[kind="primary"]:hover, .st-key-w_end div.stButton > button[kind="primary"]:hover {{
  background:#F0533E !important; border-color:#F0533E !important; }}
.w-langs {{ margin-top: 14px !important; }}
[class*="st-key-chap_"] {{ margin-top: 26px; padding: clamp(14px,2.4vw,26px) !important; border-radius: 24px;
  background:#FFFFFF; border:1px solid {BORDER}; }}
.chap {{ padding-left: 16px; border-left: 5px solid var(--blue); }}
.chap.acc-coral {{ border-color: var(--coral); }} .chap.acc-green {{ border-color: var(--green); }}
.chap.acc-sun {{ border-color: var(--sun); }}
.chap-eyebrow {{ font-size:.78rem; font-weight:800; letter-spacing:.09em; text-transform:uppercase; color:{TEXT_MUTED}; }}
.chap h2 {{ font-family:{HEAD_FONT}; font-size: clamp(1.4rem, 1.1rem + 1.2vw, 2.1rem) !important; font-weight:800; color:{TEXT_MAIN};
  margin: 6px 0 10px !important; line-height:1.2; letter-spacing:-.01em !important; text-wrap: balance; }}
.chap p {{ font-size: 1.04rem; line-height:1.7; color:{TEXT_BODY}; margin:0; }}
.w-more {{ display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap: 14px; }}
.wm-card {{ background:#FFFFFF; border:1px solid {BORDER}; border-radius: 20px; padding: 12px 12px 16px; }}
.wm-card h4 {{ margin: 12px 4px 4px !important; font-size:1.05rem; color:{TEXT_MAIN}; }}
.wm-card p {{ margin: 0 4px; color:{TEXT_MUTED}; font-size:.93rem; line-height:1.55; }}
.st-key-w_end {{ margin-top: 30px; border-radius: 24px; padding: clamp(18px,3vw,30px) !important; background:#EFF4FF; border:1px solid #D6E2FF; }}

/* about-you step */
.i-head {{ margin-top: 8px !important; }}
.st-key-i_back div.stButton > button {{ background: transparent !important; border:0 !important; box-shadow:none !important;
  color:{TEXT_MUTED} !important; padding: 0 !important; min-height:0 !important; }}
[class*="st-key-choice_"] {{ background:#FFFFFF; border:2px solid {BORDER}; border-radius: 20px; padding: 16px 18px !important; }}
[class*="st-key-choice_"][class*="_on"] {{ border-color: var(--blue); background:#F5F8FF; }}
.choice {{ display:flex; gap:14px; align-items:flex-start; }}
.choice h4 {{ margin: 2px 0 4px !important; font-size: 1.1rem; color:{TEXT_MAIN}; }}
.choice p {{ margin:0; color:{TEXT_MUTED}; font-size:.94rem; }}
[class*="st-key-choice_"] div.stButton > button {{ min-height: 34px !important; border-radius: 10px !important; padding: 2px 16px !important; }}

/* tour dialog */
.tour h3 {{ font-family:{HEAD_FONT}; margin: 10px 0 6px !important; font-size: 1.35rem; color:{TEXT_MAIN}; }}
.tour p {{ font-size: 1.02rem; line-height: 1.6; color:{TEXT_BODY}; margin: 0 0 6px; }}
.tour-dots {{ display:flex; gap:6px; }}
.tour-dots span {{ width: 26px; height: 6px; border-radius: 999px; background:#E2E8F0; }}
.tour-dots span.on {{ background: var(--coral); }}
.tour-count {{ font-size:.8rem; color:{TEXT_MUTED}; font-weight:700; }}
.st-key-replay_story div.stButton > button {{ background: transparent !important; border:0 !important; color:{TEXT_MUTED} !important;
  box-shadow:none !important; }}

@media (max-width: 900px) {{ .w-more {{ grid-template-columns: 1fr; }} }}
@media (max-width: 760px) {{ .chap {{ margin-top: 8px; }} .sr-step {{ font-size: .82rem; }} }}
/* header right: guide + language side by side */
.st-key-sitehdr .stColumn:last-child > .stVerticalBlock {{ flex-direction: row !important; align-items: center;
  gap: 8px !important; flex-wrap: nowrap; }}
.st-key-sitehdr .stColumn:last-child > .stVerticalBlock > .stElementContainer {{ width: auto !important; }}
.st-key-sitehdr .stColumn:last-child > .stVerticalBlock > .st-key-lang_choice {{ flex: 1 1 auto; min-width: 0; }}
.st-key-sitehdr .st-key-guide_btn button[kind="secondary"] {{ min-height: 36px !important; padding: 4px 12px !important;
  border-radius: 10px !important; background:#FFF7E6 !important; border:1px solid #FFE1A6 !important; white-space: nowrap !important; }}
.st-key-sitehdr .st-key-guide_btn button[kind="secondary"] * {{ color:#9A5B00 !important; font-weight:700 !important; white-space: nowrap !important; }}
@media (max-width: 640px) {{ .st-key-sitehdr .stColumn:last-child > .stVerticalBlock {{ flex-wrap: wrap; }} }}
</style>
"""


# ---------------------------------------------------------------------------
# Cached Resources
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_embedder() -> Param2Embedder:
    return Param2Embedder()


@st.cache_resource(show_spinner="Loading pre-computed Param 2 vector index…")
def get_index() -> VectorIndex:
    try:
        return VectorIndex()
    except RuntimeError as exc:  # index built from an older knowledge base
        idx = VectorIndex(index_path=Path("__missing__.npz"))
        idx.stale_reason = str(exc)
        return idx


def esc(s: str) -> str:
    return html.escape(str(s))


def verification_badge(status: str) -> str:
    if status == "verified":
        return '<span class="badge b-verified">✔ VERIFIED NHM/ICMR GUIDANCE</span>'
    return '<span class="badge b-draft">NHM/ICMR-ALIGNED GUIDANCE · DRAFT, CLINICIAN REVIEW PENDING</span>'


def mode_badge(source: str) -> str:
    label = {
        SOURCE_CACHE: "Param 2 · pre-computed cache",
        SOURCE_LIVE: "Param 2 · live API",
        SOURCE_NGRAM: "Offline n-gram fallback (no AI)",
    }[source]
    return f'<span class="badge b-mode">{esc(label)}</span>'


def confidence_ring_svg(score: float) -> str:
    pct = max(0.0, min(1.0, score))
    radius = 24
    circ = 2.0 * math.pi * radius
    offset = circ * (1.0 - pct)
    ring_color = MINT if pct >= 0.68 else PRIMARY
    return (
        f'<svg width="62" height="62" viewBox="0 0 62 62" aria-label="Confidence {pct * 100:.0f}%">'
        f'<circle cx="31" cy="31" r="{radius}" fill="none" stroke="#E2E8F0" stroke-width="6"/>'
        f'<circle cx="31" cy="31" r="{radius}" fill="none" stroke="{ring_color}" stroke-width="6" '
        f'stroke-linecap="round" stroke-dasharray="{circ:.2f}" stroke-dashoffset="{offset:.2f}" '
        f'transform="rotate(-90 31 31)"/>'
        f'<text x="31" y="35" text-anchor="middle" font-size="13" font-weight="800" fill="{TEXT_MAIN}">'
        f'{pct * 100:.0f}%</text></svg>'
    )


def score_bar(label: str, score: float) -> None:
    pct = max(0.0, min(1.0, score))
    st.markdown(
        f"<div class='muted' style='margin-top:8px'>{esc(label)}: "
        f"<b style='color:{PRIMARY}'>{pct * 100:.1f}%</b> (cosine {score:.3f})</div>"
        f"<div class='conf-bar-track'><div class='conf-bar-fill' style='width:{pct * 100:.1f}%'></div></div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Top bar, language switch and page navigation (website-style)
# ---------------------------------------------------------------------------
st.markdown(CSS, unsafe_allow_html=True)
if "ui" not in st.session_state:
    st.session_state.ui = "en"
if "page" not in st.session_state:
    st.session_state.page = "home"
# Storybook flow: welcome story -> "about you" -> the tools. Tour = first-visit helper dialogs.
st.session_state.setdefault("stage", "welcome")
st.session_state.setdefault("info_mode", "citizen")
st.session_state.setdefault("tour_step", None)
st.session_state.setdefault("tour_seen", False)
if st.session_state.stage == "info":
    _m = st.session_state.info_mode
    if st.session_state.get("asha_patient" if _m == "asha" else "patient"):
        st.session_state.stage = "app"
        st.session_state.page = "asha" if _m == "asha" else "triage"
        if not st.session_state.tour_seen:
            st.session_state.tour_step = 0
L = T[st.session_state.ui]
ui = st.session_state.ui

emb = get_embedder()
index = get_index()
if getattr(index, "stale_reason", None):
    st.warning("The saved Param 2 index was built from an older knowledge base, so the app is using the offline "
               "n-gram fallback. Run `python build_index.py` and then `python evaluate.py --update-readme`.")
live_ok, live_why = emb.live_status()

if index.has_param2 and live_ok:
    status_pill_cls = "status-pill"
    status_pill_txt = f"Param 2 · {index.native_dim}d · Live"
elif index.has_param2:
    status_pill_cls = "status-pill"
    status_pill_txt = f"Param 2 · {index.native_dim}d · Offline-ready"
else:
    status_pill_cls = "status-pill offline"
    status_pill_txt = "Offline n-gram fallback"

LOGO_SVG = (
    f'<svg width="40" height="40" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg" style="flex-shrink:0">'
    f'<defs><linearGradient id="adGrad" x1="0" y1="0" x2="40" y2="40" gradientUnits="userSpaceOnUse">'
    f'<stop offset="0%" stop-color="{PRIMARY}"/><stop offset="100%" stop-color="{MINT}"/>'
    f'</linearGradient></defs>'
    f'<rect width="40" height="40" rx="11" fill="url(#adGrad)"/>'
    f'<path d="M9 21H14.5L17.5 13L21.5 27L24.5 18.5L26.5 21H31" stroke="#FFFFFF" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>'
    f'</svg>'
)

PAGES = ["home", "triage", "asha", "lab", "bench", "about"]
NAV_ICONS = ["house", "clipboard2-pulse", "person-badge", "file-earmark-medical", "bar-chart-line", "info-circle"]


def go_to(page: str) -> None:
    """Navigation callback (also used by CTA buttons)."""
    st.session_state.page = page
    st.session_state.stage = "app"
    st.session_state.nav_force = PAGES.index(page)
    if option_menu is None:
        st.session_state[f"nav_{st.session_state.ui}"] = T[st.session_state.ui]["nav"][page]


def _open_tour() -> None:
    st.session_state.stage = "app"
    st.session_state.tour_step = 0


def _to_stage(stage: str) -> None:
    st.session_state.stage = stage


def _choose_info(mode: str) -> None:
    st.session_state.info_mode = mode


def _on_menu(key: str) -> None:
    labels = [T[st.session_state.ui]["nav"][p] for p in PAGES]
    sel = st.session_state.get(key)
    if sel in labels:
        st.session_state.page = PAGES[labels.index(sel)]


def _on_nav() -> None:
    key = f"nav_{st.session_state.ui}"
    label = st.session_state.get(key)
    names = T[st.session_state.ui]["nav"]
    if label is None:  # clicking the active item deselects it: keep the current page selected
        st.session_state[key] = names[st.session_state.page]
        return
    for pid, name in names.items():
        if name == label:
            st.session_state.page = pid


def _on_lang() -> None:
    choice = st.session_state.get("lang_choice")
    if choice:
        st.session_state.ui = "en" if choice == "English" else "hi"
    else:
        st.session_state.lang_choice = "English" if st.session_state.ui == "en" else "हिन्दी"


col_args = {"vertical_alignment": "center"} if _ST_VER >= (1, 36) else {}
try:
    _hdr = st.container(key="sitehdr")
except TypeError:
    _hdr = st.container()
with _hdr:
    h_left, h_right = st.columns([3.6, 1.4], **col_args)
    with h_left:
        st.markdown(
            f'<div class="topbar">'
            f'<div class="nav-brand">{LOGO_SVG}'
            f'<div><div class="nav-title">ArogyaDisha <span>· आरोग्य-दिशा</span></div>'
            f'<div class="nav-sub">{esc(L["brand_sub"])}</div></div></div>'
            f'<div class="topbar-right">'
            f'<a class="emergency-chip" href="tel:108">📞 108 · 112</a>'
            f'<div class="{status_pill_cls}"><span class="status-dot"></span><span>{esc(status_pill_txt)}</span></div>'
            f'</div></div>',
            unsafe_allow_html=True,
        )
    with h_right:
        st.button(f"? {L['guide']}", key="guide_btn", on_click=_open_tour, help=L["tour_title"])
        lang_opts = ["English", "हिन्दी"]
        if hasattr(st, "segmented_control"):
            lang_default = {} if "lang_choice" in st.session_state else {"default": lang_opts[0 if ui == "en" else 1]}
            st.segmented_control(L["lang_label"], lang_opts, key="lang_choice", on_change=_on_lang,
                                 label_visibility="collapsed", **lang_default, **STRETCH)
        else:
            st.radio(L["lang_label"], lang_opts, horizontal=True, index=0 if ui == "en" else 1,
                     key="lang_choice", on_change=_on_lang, label_visibility="collapsed")

nav_labels = [L["nav"][p] for p in PAGES]
st.markdown('<div class="nav-row"></div>', unsafe_allow_html=True)
if st.session_state.stage != "app":
    _cur = 0 if st.session_state.stage == "welcome" else 1
    st.markdown('<div class="story-rail">' + "".join(
        f'<div class="sr-step {"on" if i == _cur else ("done" if i < _cur else "")}"><span>{i + 1}</span>{esc(t)}</div>'
        for i, t in enumerate(L["rail"])) + "</div>", unsafe_allow_html=True)
elif option_menu is not None:
    option_menu(
        None, nav_labels, icons=NAV_ICONS, orientation="horizontal",
        # keyed by the current page so the highlight always follows CTA / 1-tap navigation
        default_index=PAGES.index(st.session_state.page),
        key=f"om_{ui}_{st.session_state.page}", on_change=_on_menu,
        styles={
            "container": {"padding": "4px", "background-color": SURFACE, "border": f"1px solid {BORDER}",
                          "border-radius": "14px", "box-shadow": "none"},
            "icon": {"font-size": "15px"},
            "nav-link": {"font-size": "14px", "font-weight": "600", "color": TEXT_MUTED, "margin": "0 2px",
                         "border-radius": "10px", "padding": "8px 10px", "white-space": "nowrap",
                         "--hover-color": MINT_SOFT, "font-family": "Inter, 'Segoe UI', sans-serif"},
            "nav-link-selected": {"background-color": PRIMARY, "color": "#FFFFFF"},
        },
    )
elif hasattr(st, "segmented_control"):
    nav_default = {} if f"nav_{ui}" in st.session_state else {"default": L["nav"][st.session_state.page]}
    st.segmented_control("Navigation", nav_labels, key=f"nav_{ui}", on_change=_on_nav,
                         label_visibility="collapsed", **nav_default, **STRETCH)
else:
    st.radio("Navigation", nav_labels, horizontal=True, index=PAGES.index(st.session_state.page),
             key=f"nav_{ui}", on_change=_on_nav, label_visibility="collapsed")



# ---------------------------------------------------------------------------
# Tab 1 — Symptom -> OPD triage
# ---------------------------------------------------------------------------
# Session keys per flow. "citizen" = Symptom Check, "asha" = ASHA / frontline health-worker mode.
FLOW_KEYS = {
    "citizen": {"patient": "patient", "text": "symptom_text", "run": "run_triage", "last": "last_triage", "pfx": ""},
    "asha": {"patient": "asha_patient", "text": "asha_symptom_text", "run": "asha_run", "last": "asha_last", "pfx": "asha_"},
}


def _set_symptom(q: str, mode: str = "citizen") -> None:
    k = FLOW_KEYS[mode]
    st.session_state[k["text"]] = q
    st.session_state[k["run"]] = True


def render_condition(cond: dict, score: float) -> None:
    name = cond["name_hi"] if ui == "hi" else cond["name_en"]
    pm = cond["pmjay"]
    pm_badge = (f'<span class="badge b-pmjay">🛡️ {esc(L["pmjay_yes"])}</span>' if pm["covered"]
                else f'<span class="badge b-opd">{esc(L["pmjay_no"])}</span>')
    jan_badge = f'<span class="badge b-jan">💊 {esc(L["jan"])}: {esc(cond["jan_aushadhi_category"])}</span>'
    dos = "".join(f"<li>{esc(x)}</li>" for x in cond["self_care_dos"])
    donts = "".join(f"<li>{esc(x)}</li>" for x in cond["self_care_donts"])
    prog = (f"<div class='muted' style='margin-top:4px'><b>{esc(L['programme'])}:</b> {esc(cond['programme'])}</div>"
            if cond["programme"] else "")
    st.markdown(
        f'<div class="card">'
        f'<div style="display:flex;justify-content:space-between;align-items:flex-start;gap:10px;flex-wrap:wrap">'
        f'<h3>{esc(name)}</h3><span class="badge b-pmjay">{score * 100:.1f}% match</span></div>'
        f'<div style="margin:4px 0 8px 0">{verification_badge(cond["verification_status"])}{pm_badge}{jan_badge}</div>'
        f'<div class="muted" style="margin-bottom:8px">{esc(cond["symptoms_hi"] if ui == "hi" else cond["symptoms_en"])}</div>'
        f'<div class="checklist-grid">'
        f'<div class="panel-do"><h4>✅ {esc(L["dos"])}</h4><ul>{dos}</ul></div>'
        f'<div class="panel-dont"><h4>⛔ {esc(L["donts"])}</h4><ul>{donts}</ul></div></div>'
        f'<div class="badge b-urgent">🚨 {esc(L["warning"])}: {esc(cond["red_flag_warning"])}</div>'
        f'<div class="muted" style="margin-top:8px"><b>PM-JAY Scope:</b> {esc(pm["scope"])}</div>{prog}</div>',
        unsafe_allow_html=True)


def render_stepper(active: int, mode: str = "citizen") -> None:
    labels = [L["step1"], L["step2"], L["step3"] if mode == "citizen" else L["a_step3"]]
    parts = []
    for i, lab in enumerate(labels, start=1):
        cls = "done" if i < active else ("active" if i == active else "")
        dot = "✓" if i < active else str(i)
        parts.append(f'<div class="stp {cls}"><span class="dot">{dot}</span>{esc(lab)}</div>')
    st.markdown(f'<div class="stepper">{"".join(parts)}</div>', unsafe_allow_html=True)


def _start_guest(mode: str = "citizen") -> None:
    st.session_state[FLOW_KEYS[mode]["patient"]] = {"guest": True}


def _edit_patient(mode: str = "citizen") -> None:
    st.session_state[FLOW_KEYS[mode]["patient"]] = None
    st.session_state.pop(FLOW_KEYS[mode]["last"], None)


def patient_form(mode: str = "citizen") -> None:
    """Step 1. Details live only in st.session_state; never written to disk or sent to the API."""
    k = FLOW_KEYS[mode]
    if st.session_state.get("stage") != "info":  # the story rail already shows progress on the info step
        render_stepper(1, mode)
    title, sub = (L["p_title"], L["p_sub"]) if mode == "citizen" else (L["a_title"], L["a_sub"])
    st.markdown(f'<div class="form-head"><h2>{esc(title)}</h2><p>{esc(sub)}</p></div>', unsafe_allow_html=True)
    with st.form(f"{k['pfx']}patient_form", clear_on_submit=False):
        worker = village = worker_id = ""
        if mode == "asha":
            w1, w2, w3 = st.columns([1.4, 1, 1.4])
            worker = w1.text_input(L["a_worker"], placeholder=L["a_worker_ph"], max_chars=60)
            worker_id = w2.text_input(L["a_worker_id"], placeholder="—", max_chars=30)
            village = w3.text_input(L["a_village"], placeholder=L["a_village_ph"], max_chars=80)
        c1, c2, c3 = st.columns([2, 1, 1]) if mode == "asha" else (*st.columns([2, 1]), None)
        name = c1.text_input(L["p_name"], placeholder=L["p_name_ph"], max_chars=60)
        age = c2.number_input(L["p_age"], min_value=0, max_value=120, value=None, step=1, placeholder="—")
        sex = c3.selectbox(L["a_sex"], L["a_sex_opts"], index=None, placeholder="—") if c3 is not None else ""
        c4, c5 = st.columns(2)
        state = c4.selectbox(L["p_state"], STATES_UTS, index=None, placeholder=L["p_state_ph"])
        city = c5.text_input(L["p_city"], placeholder=L["p_city_ph"], max_chars=60)
        consent = st.checkbox(L["p_consent"] if mode == "citizen" else L["a_consent"])
        st.markdown(f'<div class="privacy">{esc(L["p_privacy"])}</div>', unsafe_allow_html=True)
        submitted = st.form_submit_button(L["p_continue"], type="primary")
    if submitted:
        errors = []
        if mode == "asha" and not worker.strip():
            errors.append(L["a_err_worker"])
        if not name.strip():
            errors.append(L["p_err_name"])
        if age is None:
            errors.append(L["p_err_age"])
        if not consent:
            errors.append(L["p_err_consent"])
        for e in errors:
            st.error(e)
        if not errors:
            st.session_state[k["patient"]] = {
                "guest": False, "name": name.strip(), "age": int(age), "state": state or "", "city": city.strip(),
                "sex": sex or "", "worker": worker.strip(), "worker_id": worker_id.strip(), "village": village.strip()}
            st.rerun()
    st.button(L["p_guest"], key=f"{k['pfx']}guest_btn", on_click=_start_guest, args=(mode,))


def patient_bar(p: dict, mode: str = "citizen") -> None:
    if p.get("guest"):
        initials, title, meta = "👤", L["p_guest_chip"], ""
    else:
        initials = "".join(w[0] for w in p["name"].split()[:2]).upper() or "•"
        loc = ", ".join(x for x in (p.get("village"), p.get("city"), p.get("state")) if x)
        title = p["name"]
        meta = f'{p["age"]} {L["years"]}' + (f' · {p["sex"]}' if p.get("sex") else "") + (f" · 📍 {loc}" if loc else "")
        if p.get("worker"):
            meta += f' · {L["a_by"]}: {p["worker"]}'
    c1, c2 = st.columns([5, 1], **({"vertical_alignment": "center"} if _ST_VER >= (1, 36) else {}))
    c1.markdown(f'<div class="patient-bar"><div class="avatar">{esc(initials)}</div>'
                f'<div><div class="pb-name">{esc(title)}</div><div class="pb-meta">{esc(meta)}</div></div></div>',
                unsafe_allow_html=True)
    c2.button(L["p_edit"], key=f"{FLOW_KEYS[mode]['pfx']}edit_patient", on_click=_edit_patient, args=(mode,), **STRETCH)


def apply_age_rules(age, semantic_opd: str):
    """Deterministic age routing. Returns (final_opd, [notes])."""
    notes = []
    if age is None:
        return semantic_opd, notes
    opds = kb.opd_by_id()
    final = semantic_opd
    if age < PAEDIATRIC_MAX_AGE and semantic_opd not in PAEDIATRIC_EXEMPT_OPDS:
        final = "opd_pediatrics"
        notes.append(L["age_child"].format(opd=opds[semantic_opd]["names"][ui]))
    elif age >= ADULT_AGE and semantic_opd == "opd_pediatrics":
        final = kb.GENERAL_MEDICINE_OPD
        notes.append(L["age_adult_peds"].format(opd=opds[semantic_opd]["names"][ui]))
    if age >= SENIOR_MIN_AGE:
        notes.append(L["age_senior"])
    return final, notes


def build_summary_text(p: dict, symptoms: str, opd_id: str, flags: list, abstained: bool) -> str:
    opds = kb.opd_by_id()
    lines = ["ArogyaDisha (आरोग्य-दिशा) - Pre-visit summary", "=" * 46]
    if not p.get("guest"):
        lines.append(f"Patient   : {p['name']}, {p['age']} years")
        loc = ", ".join(x for x in (p.get("city"), p.get("state")) if x)
        if loc:
            lines.append(f"Location  : {loc}")
    lines.append(f"Prepared  : {datetime.now(tz=IST).strftime('%d %b %Y, %I:%M %p')} IST")
    lines.append(f"Symptoms  : {symptoms}")
    if flags:
        titles = [next(r for r in kb.RED_FLAGS if r['id'] == f['id'])['title_en'] for f in flags[:3]]
        lines.append(f"EMERGENCY : {', '.join(titles)} -> go to Casualty now / dial 108 or 112")
    o = opds[opd_id]
    lines.append(f"Suggested OPD: {o['names']['en']} / {o['names']['hi']}" + (" (low match confidence)" if abstained else ""))
    lines += ["", "Guidance only. Not a diagnosis, prescription or medical record.",
              "Hackathon prototype; not an official government service."]
    return "\n".join(lines)


def build_referral_slip_html(p: dict, symptoms: str, opd_id: str, res, notes: list) -> str:
    """Bilingual (English + हिन्दी) printable referral slip. Built locally; offered only as a download."""
    opds, conds = kb.opd_by_id(), kb.condition_by_id()
    o = opds[opd_id]
    now = datetime.now(tz=IST).strftime("%d %b %Y, %I:%M %p IST")
    e = esc
    guest = p.get("guest")
    loc = "" if guest else ", ".join(x for x in (p.get("village"), p.get("city"), p.get("state")) if x)

    def row(en, hi, val):
        return f"<tr><th>{e(en)}<br><span class='hi'>{e(hi)}</span></th><td>{val}</td></tr>"

    rows = [row("Date & time", "दिनांक व समय", e(now))]
    if not guest:
        rows += [row("Patient name", "मरीज़ का नाम", e(p["name"])),
                 row("Age / Sex", "उम्र / लिंग", e(f"{p['age']} yrs" + (f" / {p['sex']}" if p.get("sex") else ""))),
                 row("Village / Location", "गांव / स्थान", e(loc or "—")),
                 row("Referred by (ASHA)", "रेफ़र करने वाली (आशा)",
                     e(p.get("worker") or "—") + (f" · ID {e(p['worker_id'])}" if p.get("worker_id") else ""))]
    rows.append(row("Complaint (patient's words)", "शिकायत (मरीज़ के शब्दों में)", e(symptoms)))
    if res.red_flags:
        flags = "".join(
            f"<li><b>{e(rf['title_en'])} / {e(rf['title_hi'])}</b><br>{e(rf['action_en'])}<br><span class='hi'>{e(rf['action_hi'])}</span></li>"
            for rf in (next(r for r in kb.RED_FLAGS if r["id"] == f["id"]) for f in res.red_flags[:3]))
        rows.append(row("EMERGENCY SIGNS", "आपातकालीन संकेत", f"<div class='alert'>Go to Casualty now · Dial 108 / 112<br>"
                        f"तुरंत कैज़ुअल्टी जाएं · 108 / 112 डायल करें</div><ul>{flags}</ul>"))
    elif getattr(res, "cautions", None):
        rows.append(row("Possible urgent signs", "संभावित गंभीर संकेत",
                        "See a doctor today · call 108 if it worsens<br>आज ही डॉक्टर को दिखाएं · बिगड़े तो 108"))
    else:
        rows.append(row("Emergency signs", "आपातकालीन संकेत", "None matched / कोई नहीं मिला"))
    opd_txt = f"<b>{e(o['names']['en'])}</b><br><span class='hi'>{e(o['names']['hi'])}</span>"
    if res.abstained or res.uncertain:
        opd_txt += "<br><i>Low match confidence: clinical examination advised / कम मिलान: डॉक्टर से जांच कराएं</i>"
    if res.uncertain:
        a, b = res.opd_ranking[0][0], res.opd_ranking[1][0]
        opd_txt += (f"<br><small>Possible: {e(opds[a]['names']['en'])} or {e(opds[b]['names']['en'])} / "
                    f"संभावित: {e(opds[a]['names']['hi'])} या {e(opds[b]['names']['hi'])}</small>")
    rows.append(row("Refer to OPD", "इस ओपीडी में भेजें", opd_txt))
    if not (res.abstained or res.uncertain):
        c = conds[res.condition_ranking[0][0]]
        rows.append(row("Closest guidance card (not a diagnosis)", "निकटतम मार्गदर्शन (निदान नहीं)",
                        f"{e(c['name_en'])} / <span class='hi'>{e(c['name_hi'])}</span><br>"
                        f"<small>Go to Emergency if: {e(c['red_flag_warning'])}</small>"))
    if notes:
        rows.append(row("Routing rules applied", "लागू नियम", "<br>".join(e(n) for n in notes)))
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>ArogyaDisha referral slip</title>
<style>
 .ad-slip{{font-family:'Noto Sans','Noto Sans Devanagari',Arial,sans-serif;color:#0F172A;padding:12px;}}
 .ad-slip .slip{{max-width:760px;margin:auto;border:2px solid #0F4C81;border-radius:12px;padding:18px 22px;background:#fff;}}
 .ad-slip h1{{font-size:20px;margin:0;color:#0F4C81;line-height:1.3}} .ad-slip .sub{{color:#475569;font-size:12px;margin:2px 0 12px}}
 .ad-slip table{{width:100%;border-collapse:collapse;font-size:14px}}
 .ad-slip th,.ad-slip td{{border:1px solid #CBD5E1;padding:8px;vertical-align:top;text-align:left;overflow-wrap:anywhere}}
 .ad-slip th{{width:32%;background:#F1F5F9}} .ad-slip .hi{{color:#334155;font-weight:500}} .ad-slip ul{{margin:6px 0;padding-left:18px}}
 .ad-slip .alert{{background:#FEE2E2;color:#991B1B;font-weight:700;padding:6px 8px;border-radius:6px}}
 .ad-slip .sign{{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;margin-top:28px;font-size:13px}}
 .ad-slip .foot{{margin-top:14px;font-size:11px;color:#64748B}}
 @media print{{.ad-slip{{padding:0}} .ad-slip .slip{{border-width:1px}}}}
</style></head><body><div class="ad-slip"><div class="slip">
<h1>ArogyaDisha · आरोग्य-दिशा — OPD Referral Slip / ओपीडी रेफ़रल पर्ची</h1>
<div class="sub">Prepared by a frontline health worker using ArogyaDisha (hackathon prototype). Guidance only.</div>
<table>{''.join(rows)}</table>
<div class="sign"><span>ASHA signature / आशा हस्ताक्षर: ____________________</span><span>Counter stamp / काउंटर मुहर: __________</span></div>
<div class="foot">Not a diagnosis, prescription or medical record. Not an official government document or service.
यह निदान, पर्ची या मेडिकल रिकॉर्ड नहीं है। यह आधिकारिक सरकारी दस्तावेज़ नहीं है। Emergency: 108 / 112 · Tele-MANAS 14416.</div>
</div></div></body></html>"""


def run_flow(mode: str = "citizen") -> None:
    k = FLOW_KEYS[mode]
    title, intro = (L["nav"]["triage"], L["t1_intro"]) if mode == "citizen" else (L["nav"]["asha"], L["a_intro"])
    st.markdown(f'<div class="page-head"><h2>{esc(title)}</h2><p>{esc(intro)}</p></div>', unsafe_allow_html=True)
    p = st.session_state.get(k["patient"])
    if not p:
        patient_form(mode)
        return

    patient_bar(p, mode)
    has_result = bool(st.session_state.get(k["last"]))
    render_stepper(3 if has_result else 2, mode)
    if mode == "asha":
        greet = L["a_greet"].format(name=p["name"].split()[0]) if not p.get("guest") else L["greet_guest"]
    else:
        greet = L["greet_guest"] if p.get("guest") else L["greet"].format(name=p["name"].split()[0])
    st.markdown(f'<div class="greet">{esc(greet)}</div>', unsafe_allow_html=True)

    with _keyed(f"{k['pfx']}composer"):
        st.markdown(f'<div class="composer-lbl">{esc(L["samples"])}</div>', unsafe_allow_html=True)
        with _keyed(f"{k['pfx']}chips"):  # chips flow and wrap on every screen size (see CSS)
            for i, s in enumerate(kb.SAMPLE_SYMPTOM_QUERIES):
                tag = LANG_BADGES.get(s["lang"], s["lang"].upper())
                st.button(f"{tag} · {s['label']}", key=f"{k['pfx']}pill_{i}", on_click=_set_symptom,
                          args=(s["query"], mode))
        text = st.text_area(L["symptom_box"] if mode == "citizen" else L["a_symptom_box"], key=k["text"],
                            placeholder=L["symptom_ph"], height=110)
        clicked = st.button(L["find_opd"] if mode == "citizen" else L["a_find"], type="primary",
                            key=f"{k['pfx']}find_opd")
    if clicked or st.session_state.pop(k["run"], False):
        if not text.strip():
            st.warning(L["empty"])
            return
        with st.spinner("Param 2 semantic matching…"):
            # Only the symptom text is embedded. Patient and worker details never leave the session.
            qt = emb.embed_query(text, "triage")
            qr = emb.embed_query(text, "redflag")
            if not index.has_param2 or qt.source == SOURCE_NGRAM or qr.source == SOURCE_NGRAM:
                notice = (qt.notice if qt.source == SOURCE_NGRAM else qr.notice if qr.source == SOURCE_NGRAM
                          else "Param 2 index not built yet (run build_index.py); using deterministic n-gram matching (no AI model).")
                qt = qr = QueryEmbedding(emb.fallback.embed([text])[0], SOURCE_NGRAM, notice)
            res = index.triage(qt.vector, qr.vector, qt.source, raw_text=text)
        st.session_state[k["last"]] = {"text": text, "res": res, "source": qt.source, "notice": qt.notice}
        if not has_result:
            st.rerun()

    last = st.session_state.get(k["last"])
    if last:
        render_triage_result(p, last["text"], last["res"], last["source"], last["notice"], mode)


def page_triage() -> None:
    run_flow("citizen")


def page_asha() -> None:
    run_flow("asha")


def render_triage_result(p: dict, text: str, res, source: str, notice: str, mode: str = "citizen") -> None:
    st.markdown(f"<div class='notice'>{mode_badge(source)} {esc(notice)}</div>", unsafe_allow_html=True)
    opds = kb.opd_by_id()
    conds = kb.condition_by_id()

    # Step 1 — emergency guardrail
    if res.red_flags:
        items = ""
        for f in res.red_flags[:3]:
            rf = next(r for r in kb.RED_FLAGS if r["id"] == f["id"])
            title = rf["title_hi"] if ui == "hi" else rf["title_en"]
            action = rf["action_hi"] if ui == "hi" else rf["action_en"]
            items += (f"<li><b>{esc(title)}</b> — {esc(action)} "
                      f"<span style='opacity:.82'>({esc(f['via'])}, cosine {f['score']:.2f})</span></li>")
        st.markdown(
            f'<div class="emergency"><h2>🚨 {esc(L["emergency"])}</h2>'
            f'<p style="margin:0 0 6px 0"><b>{esc(L["matched_sign"])}:</b></p>'
            f'<ul style="margin:0;padding-left:20px">{items}</ul>'
            f'<div class="emergency-actions">'
            f'<a class="em-btn" href="tel:108">📞 {esc(L["call_108"])} (108)</a>'
            f'<a class="em-btn-alt" href="tel:112">🚑 {esc(L["call_112"])} (112)</a>'
            f'</div></div>', unsafe_allow_html=True)
        st.caption(L["routine_after"])
    elif getattr(res, "cautions", None):
        # Amber tier: near an emergency pattern, below the calibrated red threshold; routing continues
        near = []
        for f in res.cautions[:2]:
            rf = next(r for r in kb.RED_FLAGS if r["id"] == f["id"])
            near.append(f'{esc(rf["title_hi"] if ui == "hi" else rf["title_en"])} (cosine {f["score"]:.2f})')
        st.markdown(
            f'<div class="advisory"><h3>⚠️ {esc(L["caution_title"])}</h3>'
            f'<p style="margin:0 0 6px 0">{esc(L["caution_body"])}</p>'
            f'<div class="muted">{" · ".join(near)} · amber {res.thresholds.get("caution")}–{res.thresholds["red_flag"]}</div>'
            f'<div class="emergency-actions"><a class="em-btn" href="tel:108">📞 {esc(L["call_108"])} (108)</a></div>'
            f'</div>', unsafe_allow_html=True)

    age = None if p.get("guest") else p.get("age")
    if res.uncertain:
        # Step 3b — margin rule: two unrelated OPDs matched almost equally
        final_opd = kb.GENERAL_MEDICINE_OPD
        (a, sa), (b, sb) = res.opd_ranking[0], res.opd_ranking[1]
        st.markdown(
            f'<div class="advisory"><h3>⚖️ {esc(L["unsure_title"])}</h3>'
            f'<p style="margin:0 0 6px 0">{esc(L["unsure"].format(a=opds[a]["names"][ui], b=opds[b]["names"][ui]))}</p>'
            f'<div class="muted">→ <b>{esc(opds[final_opd]["names"][ui])}</b> · {esc(opds[a]["names"][ui])} {sa:.3f} vs '
            f'{esc(opds[b]["names"][ui])} {sb:.3f} · gap {res.margin:.3f} &lt; margin {res.thresholds["margin"]}</div>'
            f'</div>', unsafe_allow_html=True)
        final_opd, notes = apply_age_rules(age, final_opd)
        for n in notes:
            st.markdown(f'<div class="rule-note">ℹ️ {esc(n)}</div>', unsafe_allow_html=True)
    elif res.abstained:
        # Step 3 — responsible abstention
        final_opd = kb.GENERAL_MEDICINE_OPD
        gm = opds[final_opd]["names"][ui]
        st.markdown(
            f'<div class="advisory"><h3>⚠️ {esc(L["low_conf_title"])}</h3>'
            f'<p style="margin:0 0 6px 0">{esc(L["low_conf"])}</p>'
            f'<div class="muted">→ <b>{esc(gm)}</b> · top score {res.top_score:.3f} &lt; threshold {res.thresholds["abstain"]}</div>'
            f'</div>', unsafe_allow_html=True)
        final_opd, notes = apply_age_rules(age, final_opd)
        for n in notes:
            st.markdown(f'<div class="rule-note">ℹ️ {esc(n)}</div>', unsafe_allow_html=True)
    else:
        # Step 2 — OPD consultation card (+ deterministic age rules)
        top_opd, top_score = res.opd_ranking[0]
        final_opd, notes = apply_age_rules(age, top_opd)
        o = opds[final_opd]
        alt_name = o["names"]["en"] if ui == "hi" else o["names"]["hi"]
        pct = max(0.0, min(1.0, top_score)) * 100.0
        diff_html = ""
        if final_opd == top_opd and len(res.opd_ranking) > 1:
            sec_opd, sec_score = res.opd_ranking[1]
            diff = top_score - sec_score
            if diff <= 0.03:
                note = L["close_diff_note"].format(diff=diff * 100.0)
                diff_html = (f'<div class="diff-callout"><span class="badge b-draft" style="margin:0">⚖️ {esc(L["close_diff"])}</span>'
                             f'<span><b>{esc(opds[sec_opd]["names"][ui])}</b> ({sec_score * 100:.1f}%) — {esc(note)}</span></div>')
        if top_opd in res.keyword_opds:
            notes = notes + [L["kw_note"]]
        notes_html = "".join(f'<div class="rule-note">ℹ️ {esc(n)}</div>' for n in notes)
        st.markdown(
            f'<div class="opd-card"><div class="opd-grid"><div>'
            f'<div class="opd-eyebrow">{esc(L["recommended"])}</div>'
            f'<div class="opd-name-primary">🏥 {esc(o["names"][ui])}</div>'
            f'<div class="opd-name-secondary">{esc(alt_name)}</div></div>'
            f'<div class="conf-ring-wrap">{confidence_ring_svg(top_score)}<div>'
            f'<div style="font-size:0.78rem;font-weight:700;color:{TEXT_MUTED};text-transform:uppercase">{esc(L["match"])}</div>'
            f'<div style="font-size:1.05rem;font-weight:700;color:{PRIMARY}">{pct:.1f}% <span class="muted">(cos {top_score:.3f})</span></div>'
            f'</div></div></div>'
            f'<div class="conf-bar-track"><div class="conf-bar-fill" style="width:{pct:.1f}%"></div></div>'
            f'{diff_html}{notes_html}</div>', unsafe_allow_html=True)

    if mode == "asha":
        slip = build_referral_slip_html(p, text, final_opd, res, notes)
        st.markdown(f'<div class="summary"><h3>🧾 {esc(L["a_slip_title"])}</h3>'
                    f'<div class="muted">{esc(L["a_slip_note"])}</div></div>', unsafe_allow_html=True)
        if hasattr(st, "html"):
            preview = slip[slip.index("<style>"):].replace("</head><body>", "").replace("</body></html>", "")
            with st.expander(L["a_slip_preview"], expanded=True):
                st.html(preview)
        st.download_button(L["a_slip_dl"], data=slip, file_name="arogyadisha_referral_slip.html",
                           mime="text/html", key="dl_slip", type="primary")
    else:
        # Pre-visit summary (built locally; offered as a download, never uploaded anywhere)
        loc = "" if p.get("guest") else ", ".join(x for x in (p.get("city"), p.get("state")) if x)
        rows = []
        if not p.get("guest"):
            rows.append((L["summary_patient"], f'{p["name"]} · {p["age"]} {L["years"]}'))
            if loc:
                rows.append((L["summary_location"], loc))
        rows.append((L["summary_date"], datetime.now(tz=IST).strftime("%d %b %Y, %I:%M %p") + " IST"))
        rows.append((L["summary_symptoms"], text))
        if res.red_flags:
            rows.append((L["summary_alert"], "🚨 108 / 112"))
        elif getattr(res, "cautions", None):
            rows.append((L["summary_alert"], L["caution_summary"]))
        rows.append((L["summary_opd"], opds[final_opd]["names"][ui]))
        table = "".join(f"<tr><td>{esc(a)}</td><td>{esc(b)}</td></tr>" for a, b in rows)
        st.markdown(f'<div class="summary"><h3>🧾 {esc(L["summary_title"])}</h3>'
                    f'<div class="muted">{esc(L["summary_note"])}</div><table>{table}</table></div>',
                    unsafe_allow_html=True)
        st.download_button(L["summary_dl"], data=build_summary_text(p, text, final_opd, res.red_flags,
                                                                    res.abstained or res.uncertain),
                           file_name="arogyadisha_previsit_summary.txt", mime="text/plain", key="dl_summary")

    if not res.abstained:
        with st.expander(L["other_opds"]):
            for oid, sc in res.opd_ranking[1:4]:
                st.markdown(f"- **{opds[oid]['names'][ui]}** ({opds[oid]['names']['hi' if ui == 'en' else 'en']}) — **{sc * 100:.1f}%**")
        st.markdown(f"#### {L['conditions']}")
        for cid, sc in res.condition_ranking[:2]:
            render_condition(conds[cid], sc)


# ---------------------------------------------------------------------------
# Tab 2 — Lab report decoder
# ---------------------------------------------------------------------------
def _set_lab(q: str) -> None:
    st.session_state.lab_text = q
    st.session_state.run_lab = True


def page_lab() -> None:
    st.markdown(f'<div class="page-head"><h2>{esc(L["nav"]["lab"])}</h2><p>{esc(L["t2_intro"])}</p></div>', unsafe_allow_html=True)
    with _keyed("lab_composer"):
        st.markdown(f'<div class="composer-lbl">{esc(L["lab_samples"])}</div>', unsafe_allow_html=True)
        with _keyed("lab_chips"):
            for i, term in enumerate(kb.SAMPLE_LAB_QUERIES):
                st.button(term, key=f"lab_{i}", on_click=_set_lab, args=(term,))
        lc1, lc2 = st.columns([2, 1])
        with lc1:
            lab_text = st.text_input(L["lab_box"], key="lab_text", placeholder=L["lab_ph"])
        with lc2:
            lang_codes = list(kb.LAB_LANGUAGES)
            out_lang = st.selectbox(L["out_lang"], lang_codes, index=1, format_func=lambda c: kb.LAB_LANGUAGES[c])
        go_lab = st.button(L["decode"], type="primary", key="decode")
    if go_lab or st.session_state.pop("run_lab", False):
        if not lab_text.strip():
            st.warning(L["empty"])
        else:
            q = emb.embed_query(lab_text, "lab")
            if not index.has_param2 and q.source != SOURCE_NGRAM:
                q = QueryEmbedding(
                    emb.fallback.embed([lab_text])[0],
                    SOURCE_NGRAM,
                    "Param 2 index not built yet (run build_index.py); using deterministic n-gram matching (no AI model).",
                )
            ranking = index.decode_lab(q.vector, q.source)
            space = index.space_for(q.source)
            st.markdown(f"<div class='notice'>{mode_badge(q.source)} {esc(q.notice)}</div>", unsafe_allow_html=True)
            labs, opds = kb.lab_by_id(), kb.opd_by_id()
            lid, sc = ranking[0]
            if sc < THRESHOLDS[space]["abstain"]:
                st.markdown(
                    f"<div class='advisory'><h3>⚠️ {esc(L['low_conf_title'])}</h3><p>{esc(L['lab_low'])}</p></div>",
                    unsafe_allow_html=True,
                )
            else:
                lab = labs[lid]
                urg_cls = "b-urgent" if lab["urgency"] == "urgent" else ("b-draft" if lab["urgency"] == "soon" else "b-jan")
                eng = "" if out_lang == "en" else f"<div class='muted' style='margin-top:8px'><b>English:</b> {esc(lab['explain']['en'])}</div>"
                spec_name = opds[lab["opd_id"]]["names"][out_lang]
                spec_en = opds[lab["opd_id"]]["names"]["en"]
                spec_sub = "" if out_lang == "en" else f" · {esc(spec_en)}"
                st.markdown(
                    f'<div class="card">'
                    f'<div style="display:flex;justify-content:space-between;align-items:flex-start;gap:10px;flex-wrap:wrap">'
                    f'<h3>🧪 {esc(lab["term"])}</h3>'
                    f'<span class="badge b-pmjay">{sc * 100:.1f}% match</span>'
                    f'</div>'
                    f'<div style="margin:4px 0 6px 0">'
                    f'{verification_badge(lab["verification_status"])}'
                    f'<span class="badge {urg_cls}">{esc(URGENCY[lab["urgency"]][out_lang])}</span>'
                    f'</div>'
                    f'<div class="explain" lang="{out_lang}">{esc(lab["explain"][out_lang])}</div>'
                    f'{eng}'
                    f'<div class="specialist-box">'
                    f'<div>'
                    f'<div class="specialist-label">👩‍⚕️ {esc(L["specialist_callout"])} · {esc(CONSULT[out_lang])}</div>'
                    f'<div class="specialist-name">{esc(spec_name)}<span class="muted" style="font-weight:500">{spec_sub}</span></div>'
                    f'</div>'
                    f'<span class="badge b-jan">OPD Referral</span>'
                    f'</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                score_bar(L["match"], sc)
            with st.expander(L["other_matches"]):
                for oid, s2 in ranking[1:4]:
                    st.markdown(f"- **{labs[oid]['term']}** — **{s2 * 100:.1f}%**")


# ---------------------------------------------------------------------------
# Tab 3 — Benchmark & Matryoshka explorer
# ---------------------------------------------------------------------------
def _layout(fig: go.Figure, title: str, yfmt: str = ".0%", ymax=None) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=TEXT_MAIN)),
        template="plotly_white",
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family="Inter, Noto Sans Devanagari, sans-serif", size=13, color=TEXT_BODY),
        margin=dict(l=12, r=12, t=52, b=12),
        height=360,
        bargap=0.25,
        bargroupgap=0.08,
        legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"),
        hoverlabel=dict(bgcolor=SURFACE, font_size=13),
    )
    fig.update_yaxes(tickformat=yfmt, gridcolor="#EDF2F7", zeroline=False, range=[0, ymax] if ymax else None)
    fig.update_xaxes(showgrid=False)
    return fig


CONCEPT_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # validated categorical slots, fixed order
CONCEPT_SYMBOLS = ["circle", "square", "diamond", "triangle-up"]  # secondary encoding, not colour alone


def _rebuild_hint(what: str) -> None:
    st.info(f"{what} appears after the new query splits are embedded with Param 2. Run "
            "`python build_index.py` (needs the API key, before 17 Dec 6 PM IST) and then "
            "`python evaluate.py --update-readme`.")


def render_bench_extras(results: dict) -> None:
    """Cross-lingual map, threshold calibration and the held-out splits (all from cached vectors)."""
    # 1) Cross-lingual map -------------------------------------------------
    st.markdown('<div class="section-title">Same symptom, seven languages</div>', unsafe_allow_html=True)
    cl = results.get("cross_lingual")
    if not cl:
        _rebuild_hint("The cross-lingual map")
    else:
        st.markdown(
            f'<div class="cl-kpis">'
            f'<div class="stat"><div class="num">{cl["mean_cos_same_symptom"]:.2f}</div>'
            f'<div class="cap">Mean cosine, same symptom across languages</div></div>'
            f'<div class="stat"><div class="num">{cl["mean_cos_different_symptom"]:.2f}</div>'
            f'<div class="cap">Mean cosine, different symptoms</div></div>'
            f'<div class="stat"><div class="num">{cl["nearest_neighbour_same_symptom"] * 100:.0f}%</div>'
            f'<div class="cap">Nearest neighbour is the same symptom in another language</div></div></div>',
            unsafe_allow_html=True)
        pts = pd.DataFrame(cl["points"])
        fig = go.Figure()
        for i, concept in enumerate(dict.fromkeys(pts["concept"])):
            d = pts[pts["concept"] == concept]
            fig.add_scatter(
                x=d["x"], y=d["y"], mode="markers+text", name=concept, text=d["lang"],
                textposition="top center", textfont=dict(size=11, color=TEXT_BODY),
                customdata=d["text"],
                marker=dict(size=13, color=CONCEPT_COLORS[i % 4], symbol=CONCEPT_SYMBOLS[i % 4],
                            line=dict(color=SURFACE, width=2)),
                hovertemplate="<b>" + concept + "</b> · %{text}<br>%{customdata}<extra></extra>")
        ev = cl.get("explained_variance", [0, 0])
        _layout(fig, "Param 2 query vectors projected to 2D (PCA via numpy SVD)", yfmt=".2f")
        fig.update_layout(height=440)
        fig.update_xaxes(title=f"PC1 ({ev[0] * 100:.0f}% variance)", zeroline=False, showticklabels=False)
        fig.update_yaxes(title=f"PC2 ({ev[1] * 100:.0f}% variance)", showticklabels=False)
        st.plotly_chart(fig, **STRETCH)
        st.caption("Each colour/shape is one symptom written in 7 languages (label = language). Tight clusters by "
                   "colour mean the model maps meaning, not script. PCA is plain linear algebra; no extra model.")

    # 2) Threshold calibration --------------------------------------------
    _thr = results.get("thresholds", {})
    st.markdown(f'<div class="section-title">Why abstain {_thr.get("abstain", 0.52)} and red flag {_thr.get("red_flag", 0.76)}? '
                'Threshold calibration</div>', unsafe_allow_html=True)
    cal = results.get("calibration")
    if not cal:
        _rebuild_hint("The calibration curves")
    else:
        ch = cal["chosen"]
        a = pd.DataFrame(cal["abstain"])
        r = pd.DataFrame(cal["red_flag"])
        c1, c2 = st.columns(2)
        f1 = go.Figure()
        for col, label, color in [("coverage", "Answered (coverage)", CONCEPT_COLORS[0]),
                                  ("answered_accuracy", "Accuracy when answered", CONCEPT_COLORS[1]),
                                  ("vague_abstain", "Vague queries abstained", CONCEPT_COLORS[2])]:
            f1.add_scatter(x=a["t"], y=a[col], name=label, mode="lines", line=dict(color=color, width=2),
                           hovertemplate="threshold %{x:.2f}: %{y:.0%}<extra>" + label + "</extra>")
        f1.add_vline(x=ch["abstain"], line=dict(color=TEXT_MAIN, dash="dash", width=1.5),
                     annotation_text=f"chosen {ch['abstain']}", annotation_position="top right")
        _layout(f1, "Abstain threshold (top match score)", ymax=1.05)
        f1.update_xaxes(title="cosine threshold")
        c1.plotly_chart(f1, **STRETCH)

        f2 = go.Figure()
        for col, label, color in [("recall", "Emergencies caught", CONCEPT_COLORS[0]),
                                  ("false_alarm", "False alarms on routine queries", CONCEPT_COLORS[1])]:
            f2.add_scatter(x=r["t"], y=r[col], name=label, mode="lines", line=dict(color=color, width=2),
                           hovertemplate="threshold %{x:.2f}: %{y:.0%}<extra>" + label + "</extra>")
        f2.add_vline(x=ch["red_flag"], line=dict(color=TEXT_MAIN, dash="dash", width=1.5),
                     annotation_text=f"chosen {ch['red_flag']}", annotation_position="top right")
        _layout(f2, "Semantic red-flag threshold", ymax=1.05)
        f2.update_xaxes(title="cosine threshold")
        c2.plotly_chart(f2, **STRETCH)
        st.caption(f"Curves from {cal['n_answerable']} answerable + {cal['n_vague']} vague queries (abstain) and "
                   f"{cal['n_emergency']} emergencies vs {cal['n_routine']} routine queries (red flag). The keyword "
                   "red-flag rules run independently of this threshold, so recall in the app is higher than the "
                   "semantic curve alone.")
        tc = results.get("threshold_calibration")
        if tc:
            st.info(f"Calibrated from the 50 labelled benchmark queries ({tc['rule']}): abstain "
                    f"**{results['thresholds']['abstain']}** (never below the spec value 0.52), margin "
                    f"**{results['thresholds'].get('margin')}**, red flag **{results['thresholds'].get('red_flag')}** (lowest value with at most 1 of the "
                    f"50 routine queries flagged, within 0.60–0.95), amber caution from **{results['thresholds'].get('caution', '—')}** (see a doctor today, still routed to the OPD). Param 2 top scores on the benchmark ranged "
                    f"{tc['top_score_range'][0]}–{tc['top_score_range'][1]}, so a fixed textbook threshold alone "
                    "rarely fires. The messy held-out split below is not used for calibration.")
        with st.expander("Calibration data (table view)"):
            st.dataframe(a.merge(r, on="t"), hide_index=True, **STRETCH)

    # 3) Held-out splits ---------------------------------------------------
    st.markdown('<div class="section-title">Held-out messy queries</div>', unsafe_allow_html=True)
    for key, title in [("messy_heldout", "Messy held-out split (typos, mixed script, vague)"),
                       ("real_users", "Real user queries")]:
        sp = results.get(key)
        if not sp or not sp.get("available"):
            if key == "real_users":
                st.caption("Real-user split: empty. Add anonymised queries to `REAL_USER_QUERIES` in "
                           "`data/knowledge_base.py`, then re-run `build_index.py` and `evaluate.py`.")
            else:
                _rebuild_hint("The messy held-out split")
            continue
        st.markdown(f"**{title}** · {sp['n']} queries")
        k = st.columns(4)
        k[0].metric("OPD Top-1", f"{sp['opd']['top1'] * 100:.0f}%")
        k[1].metric("OPD Recall@3", f"{sp['opd']['recall3'] * 100:.0f}%")
        k[2].metric("Routed correctly", f"{(sp.get('routed_accuracy') or 0) * 100:.0f}%")
        k[3].metric("Vague → General Medicine", f"{sp['vague_abstain_rate'] * 100:.0f}%" if sp.get("vague_n") else "—")
        with st.expander(f"{title}: per-query rows"):
            st.dataframe(pd.DataFrame(sp["rows"]), hide_index=True, **STRETCH)


def page_benchmark() -> None:
    st.markdown(f'<div class="page-head"><h2>{esc(L["nav"]["bench"])}</h2></div>', unsafe_allow_html=True)
    st.markdown(
        "Quantitative retrieval evaluation computed by `evaluate.py` over the **50-query cross-lingual "
        "test set** (Hindi, Tamil, Marathi, Bengali, Telugu, Hinglish). Zero LLMs: cosine similarity on "
        "L2-normalised Param 2 vectors only."
    )
    if st.button("Re-run evaluation now", type="primary", key="rerun_eval"):
        with st.spinner("Evaluating 50 queries…"):
            evaluate(quiet=True)
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8")) if RESULTS_PATH.exists() else None
    if results is not None and results.get("space") == "ngram" and index.has_param2:
        results = None  # Param 2 index was built after the baseline run: refresh
    if results is None:
        with st.spinner("No eval_results.json yet — evaluating…"):
            results = evaluate(quiet=True)

    if results["space"] != "param2":
        st.warning(
            "These numbers are the **deterministic n-gram baseline (no AI model)** because the Param 2 index/cache "
            "has not been built. Run `python build_index.py` with a valid key, then `python evaluate.py`."
        )
    else:
        st.success(f"Model: `{results['model']}` · native {results['native_dim']}d · generated {results['generated_at'][:16]} IST")

    o = results["overall"]
    k = st.columns(4)
    k[0].metric("OPD Top-1 accuracy", f"{o['opd']['top1'] * 100:.1f}%")
    k[1].metric("OPD Recall@3", f"{o['opd']['recall3'] * 100:.1f}%")
    k[2].metric("OPD MRR", f"{o['opd']['mrr']:.3f}")
    k[3].metric("Condition Top-1", f"{o['condition']['top1'] * 100:.1f}%")
    st.caption(
        f"Abstention rate: {o['abstention_rate'] * 100:.1f}% (threshold {results['thresholds']['abstain']}) · "
        f"Red-flag semantic false alarms on non-emergency queries: {o['red_flag_false_alarm_rate'] * 100:.1f}%"
    )

    langs = [(c, n) for c, n in results["languages"].items() if c in results["by_language"]]
    names = [n for _, n in langs]
    fig = go.Figure()
    for (metric, label), color in zip([("top1", "Top-1"), ("recall3", "Recall@3"), ("mrr", "MRR")], SERIES):
        vals = [results["by_language"][c]["opd"][metric] for c, _ in langs]
        fig.add_bar(
            x=names,
            y=vals,
            name=label,
            marker=dict(color=color, line=dict(color=SURFACE, width=2)),
            hovertemplate="%{x}<br>" + label + ": %{y:.1%}<extra></extra>",
        )
    st.plotly_chart(_layout(fig, "OPD routing by query language", ymax=1.05), **STRETCH)

    if results["matryoshka"]:
        m = pd.DataFrame(results["matryoshka"])
        mc1, mc2 = st.columns(2)
        f1 = go.Figure()
        f1.add_scatter(
            x=m["dim"].astype(str) + "d",
            y=m["opd_top1"],
            name="OPD Top-1",
            mode="lines+markers",
            line=dict(color=SERIES[0], width=3),
            marker=dict(size=9, line=dict(color=SURFACE, width=2)),
            hovertemplate="%{x}: %{y:.1%}<extra>OPD Top-1</extra>",
        )
        f1.add_scatter(
            x=m["dim"].astype(str) + "d",
            y=m["condition_top1"],
            name="Condition Top-1",
            mode="lines+markers",
            line=dict(color=SERIES[1], width=3),
            marker=dict(size=9, line=dict(color=SURFACE, width=2)),
            hovertemplate="%{x}: %{y:.1%}<extra>Condition Top-1</extra>",
        )
        mc1.plotly_chart(_layout(f1, "Matryoshka: accuracy vs dimensions", ymax=1.05), **STRETCH)

        f2 = go.Figure()
        f2.add_bar(
            x=m["dim"].astype(str) + "d",
            y=m["index_kb"],
            marker=dict(color=SERIES[1]),
            name="Index size",
            text=[f"{v} KB" for v in m["index_kb"]],
            textposition="outside",
            hovertemplate="%{x}: %{y} KB<extra></extra>",
        )
        mc2.plotly_chart(_layout(f2, "Matryoshka: knowledge-base index size (float32)", yfmt=",.0f"), **STRETCH)
        st.markdown(
            "**Rural PHC takeaway:** 256d vectors use **8x less memory** than 2048d. "
            "Compare the accuracy drop above to decide the smallest safe dimension."
        )
        st.dataframe(
            m.rename(
                columns={
                    "dim": "Dimensions",
                    "bytes_per_vector": "Bytes/vector",
                    "index_kb": "Index KB",
                    "compression_vs_native": "Compression",
                    "opd_top1": "OPD Top-1",
                    "opd_mrr": "OPD MRR",
                    "condition_top1": "Condition Top-1",
                    "condition_mrr": "Condition MRR",
                }
            ),
            hide_index=True,
            **STRETCH,
        )
    else:
        st.info("Matryoshka comparison appears once the Param 2 index is built (2048d → 256d slicing).")

    render_bench_extras(results)

    with st.expander("Per-query results (table view)"):
        st.dataframe(pd.DataFrame(results["per_query"]), hide_index=True, **STRETCH)
    with st.expander("Model call audit (this session)"):
        st.markdown(
            "All Param 2 calls go through `embedder.Param2Embedder._post_embeddings` "
            "(`POST {BHARATGEN_API_BASE}/embeddings`). Calls made by this running app:"
        )
        st.dataframe(
            pd.DataFrame(emb.call_log) if emb.call_log else pd.DataFrame([{"calls": 0}]),
            hide_index=True,
            **STRETCH,
        )



# ---------------------------------------------------------------------------
# Home and About pages
# ---------------------------------------------------------------------------
def _load_results():
    if RESULTS_PATH.exists():
        try:
            return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
    return None


def _try(kind: str) -> None:
    """'Try in 1 tap' callbacks: start a guest session and run a pre-cached example."""
    samples = {s["label"]: s["query"] for s in kb.SAMPLE_SYMPTOM_QUERIES}
    if kind in ("emergency", "migraine"):
        if not st.session_state.get("patient"):
            st.session_state.patient = {"guest": True}
        label = "seene mein tez dard (emergency)" if kind == "emergency" else "ஒற்றைத் தலைவலி"
        _set_symptom(samples[label], "citizen")
        go_to("triage")
    elif kind == "asha":
        if not st.session_state.get("asha_patient"):
            st.session_state.asha_patient = {"guest": True}
        _set_symptom(samples["স্তনে চাকা"], "asha")
        go_to("asha")
    else:
        st.session_state.lab_text = "Elevated HbA1c"
        st.session_state.run_lab = True
        go_to("lab")


# Inline stroke icons (24x24, drawn here; no icon font or network needed)
_ICON_PATHS = {
    "shield": '<path d="M12 3l7 3v6c0 4.5-3 8-7 9-4-1-7-4.5-7-9V6l7-3z"/><path d="M9 12l2 2 4-4"/>',
    "target": '<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="4"/><circle cx="12" cy="12" r="0.8"/>',
    "search": '<circle cx="11" cy="11" r="6.5"/><path d="M16 16l4.5 4.5"/>',
    "wifi": '<path d="M2 8.5a15 15 0 0 1 20 0"/><path d="M5.5 12a10 10 0 0 1 13 0"/><path d="M9 15.5a5 5 0 0 1 6 0"/><circle cx="12" cy="19" r="0.9"/>',
    "users": '<circle cx="9" cy="8" r="3.5"/><path d="M2.5 20c.6-3.6 3.2-5.5 6.5-5.5s5.9 1.9 6.5 5.5"/><path d="M16 4.6a3.5 3.5 0 0 1 0 6.8"/><path d="M18 14.8c2 .7 3.2 2.4 3.5 5.2"/>',
    "flask": '<path d="M9 3h6"/><path d="M10 3v6L4.5 19a1.5 1.5 0 0 0 1.3 2h12.4a1.5 1.5 0 0 0 1.3-2L14 9V3"/><path d="M7.5 15h9"/>',
    "globe": '<circle cx="12" cy="12" r="9"/><path d="M3 12h18"/><path d="M12 3c2.5 2.6 3.8 5.6 3.8 9s-1.3 6.4-3.8 9c-2.5-2.6-3.8-5.6-3.8-9S9.5 5.6 12 3z"/>',
    "check": '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
    "bolt": '<path d="M13 2L4 14h7l-1 8 9-12h-7l1-8z"/>',
    "siren": '<path d="M7 18v-6a5 5 0 0 1 10 0v6"/><path d="M5 21h14"/><path d="M12 3v1.5M4.2 6.2l1 1M19.8 6.2l-1 1"/>',
    "brain": '<path d="M9 4a3 3 0 0 0-3 3 3 3 0 0 0-2 5 3 3 0 0 0 2 5 3 3 0 0 0 6 1V5a2 2 0 0 0-3-1z"/><path d="M15 4a3 3 0 0 1 3 3 3 3 0 0 1 2 5 3 3 0 0 1-2 5 3 3 0 0 1-6 1"/>',
    "arrow": '<path d="M5 12h14"/><path d="M13 6l6 6-6 6"/>',
}


def icon(name: str, size: int = 22) -> str:
    return (f'<svg class="ic" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            f'{_ICON_PATHS[name]}</svg>')


_ECG_D = "M0 32 H120 L135 32 L145 18 L155 32 H170 L182 4 L196 56 L208 22 L216 32 H400"
ECG_SVG = (f'<svg class="ecg" viewBox="0 0 400 60" preserveAspectRatio="none" aria-hidden="true">'
           f'<path class="base" d="{_ECG_D}"/><path class="live" d="{_ECG_D}"/></svg>')

HERO_LANGS = ["हिन्दी", "मराठी", "தமிழ்", "বাংলা", "తెలుగు", "ગુજરાતી", "ಕನ್ನಡ", "മലയാളം", "ਪੰਜਾਬੀ", "ଓଡ଼ିଆ", "Hinglish"]


def _hero_preview_card() -> str:
    """Static product preview in the hero (HTML + CSS animation only)."""
    steps = "".join(
        f'<div class="pv-step"><span class="pv-dot">{icon("check", 14)}</span>'
        f'<div><div class="pv-k">{esc(k)}</div><div class="pv-v">{esc(v)}</div></div></div>'
        for k, v in L["preview_steps"])
    return (f'<div class="pv-card"><div class="pv-top"><span></span><span></span><span></span>'
            f'<b>{esc(L["preview_title"])}</b></div>{ECG_SVG}'
            f'<div class="pv-q">{esc(L["preview_q"])}</div>{steps}'
            f'<div class="pv-bar"><div></div></div>'
            f'<div class="pv-foot"><span class="badge b-opd">{esc(L["pmjay_no"])}</span>'
            f'<span class="badge b-jan">Jan Aushadhi</span></div></div>')


def _keyed(key: str):
    try:
        return st.container(key=key)
    except TypeError:  # very old Streamlit: plain container, CSS hooks simply don't apply
        return st.container()


def page_home() -> None:
    # 1) Hero ---------------------------------------------------------------
    trust = "".join(f'<li>{icon("check", 16)}<span>{esc(t)}</span></li>' for t in L["trust"])
    with _keyed("hero"):
        left, right = st.columns([1.3, 1], gap="large")
        with left:
            st.markdown(f'<div class="hero-copy"><span class="hero-eyebrow">{esc(L["hero_eyebrow"])}</span>'
                        f'<h1>{L["hero_title"]}</h1><p class="lead">{esc(L["hero_sub"])}</p></div>',
                        unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            c1.button(L["cta_triage"], type="primary", key="cta_triage", on_click=go_to, args=("triage",), **STRETCH)
            c2.button(L["cta_lab"], key="cta_lab", on_click=go_to, args=("lab",), **STRETCH)
            st.markdown(f'<ul class="trust">{trust}</ul>', unsafe_allow_html=True)
        with right:
            st.markdown(_hero_preview_card(), unsafe_allow_html=True)

    # 2) Language strip -------------------------------------------------------
    st.markdown(f'<div class="lang-strip"><span class="ls-lbl">{esc(L["langs_label"])}</span>'
                + "".join(f'<span class="ls-chip">{esc(x)}</span>' for x in HERO_LANGS) + "</div>",
                unsafe_allow_html=True)

    # 3) Try in 1 tap ---------------------------------------------------------
    with _keyed("trybar"):
        st.markdown(f'<div class="try-head"><span class="try-ico">{icon("bolt", 18)}</span>'
                    f'<span class="try-title">{esc(L["try_title"])}</span>'
                    f'<span class="muted">{esc(L["try_sub"])}</span></div>', unsafe_allow_html=True)
        tcols = st.columns(4)
        for col, kind, label in zip(tcols, ("emergency", "migraine", "asha", "lab"), L["try_items"]):
            col.button(label, key=f"try_{kind}", on_click=_try, args=(kind,), **STRETCH)

    # 4) Stats panel -------------------------------------------------------------
    res = _load_results()
    opd_top1 = f'{res["overall"]["opd"]["top1"] * 100:.0f}%' if res and res.get("space") == "param2" else "—"
    stats = [("22+1", L["stat_lang"]), (opd_top1, L["stat_opd"]), (str(len(kb.RED_FLAGS)), L["stat_rf"]),
             ("0", L["stat_llm"])]
    st.markdown('<div class="stats-panel">' + "".join(
        f'<div class="sp-item"><div class="num">{esc(n)}</div><div class="cap">{esc(c)}</div></div>' for n, c in stats)
        + "</div>", unsafe_allow_html=True)

    # 5) Differentiators -----------------------------------------------------
    st.markdown(f'<div class="sec-head"><span class="sec-eyebrow">{esc(L["feat_eyebrow"])}</span>'
                f'<h2>{esc(L["feat_title"])}</h2><p>{esc(L["feat_sub"])}</p></div>', unsafe_allow_html=True)
    for row in (L["feats"][:2], L["feats"][2:]):
        cols = st.columns(2, gap="medium")
        for col, (ico, title, desc, proof, page, cta) in zip(cols, row):
            with col:
                with _keyed(f"feat_{page}"):
                    st.markdown(f'<div class="feat"><div class="feat-ico">{icon(ico, 24)}</div>'
                                f'<h3>{esc(title)}</h3><p>{esc(desc)}</p>'
                                f'<div class="feat-proof">{esc(proof)}</div></div>', unsafe_allow_html=True)
                    st.button(f"{cta} →", key=f"fbtn_{page}", on_click=go_to, args=(page,))

    # 6) How it works -----------------------------------------------------------
    st.markdown(f'<div class="sec-head"><h2>{esc(L["how_title"])}</h2></div><div class="steps">' + "".join(
        f'<div class="step-card"><div class="step-num">{n}</div><h4>{esc(t)}</h4><p>{esc(d)}</p></div>'
        for n, t, d in L["how"]) + "</div>", unsafe_allow_html=True)

    # 7) Safety ---------------------------------------------------------------
    st.markdown(f'<div class="sec-head"><h2>{esc(L["why_title"])}</h2></div><div class="why">' + "".join(
        f'<div class="why-card"><div class="why-ico">{icon(i, 20)}</div><h4>{esc(t)}</h4><p>{esc(d)}</p></div>'
        for i, t, d in L["why"]) + "</div>", unsafe_allow_html=True)

    # 8) Closing call to action ----------------------------------------------------
    with _keyed("ctaband"):
        a, b_ = st.columns([2.4, 1], vertical_alignment="center") if _ST_VER >= (1, 36) else st.columns([2.4, 1])
        a.markdown(f'<div class="cta-copy"><h3>{esc(L["cta_band_title"])}</h3><p>{esc(L["cta_band_sub"])}</p></div>',
                   unsafe_allow_html=True)
        b_.button(L["cta_triage"], type="primary", key="cta_band", on_click=go_to, args=("triage",), **STRETCH)


_ART = {"doors": ui_art.doors_confusion, "phone": ui_art.phone_guidance, "asha": ui_art.asha_village,
        "lab": ui_art.lab_report, "proof": ui_art.phone_guidance}
_CHAPTER_ACCENT = ["coral", "green", "blue", "sun"]


def page_welcome() -> None:
    """Storybook welcome: a short illustrated story that ends in one clear action."""
    with _keyed("w_hero"):
        left, right = st.columns([1.05, 1], gap="large")
        with left:
            st.markdown(f'<div class="w-copy"><span class="w-eyebrow">{esc(L["w_eyebrow"])}</span>'
                        f'<h1>{esc(L["w_title"])}</h1><p>{esc(L["w_sub"])}</p></div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            c1.button(L["w_begin"], type="primary", key="w_begin", on_click=_to_stage, args=("info",), **STRETCH)
            c2.button(L["w_skip"], key="w_skip", on_click=go_to, args=("home",), **STRETCH)
            st.markdown(f'<div class="lang-strip w-langs">' + "".join(
                f'<span class="ls-chip">{esc(x)}</span>' for x in HERO_LANGS) + "</div>", unsafe_allow_html=True)
        with right:
            st.markdown(f'<div class="w-art">{ui_art.hero_queue()}</div>', unsafe_allow_html=True)

    for i, (eyebrow, title, body, art) in enumerate(L["chapters"]):
        with _keyed(f"chap_{i}"):
            cols = st.columns([1, 1.1], gap="large")
            art_col, txt_col = (cols[0], cols[1]) if i % 2 == 0 else (cols[1], cols[0])
            art_col.markdown(f'<div class="w-art">{_ART[art]()}</div>', unsafe_allow_html=True)
            txt_col.markdown(f'<div class="chap acc-{_CHAPTER_ACCENT[i]}"><span class="chap-eyebrow">{esc(eyebrow)}</span>'
                             f'<h2>{esc(title)}</h2><p>{esc(body)}</p></div>', unsafe_allow_html=True)

    st.markdown(f'<div class="sec-head"><h2>{esc(L["w_more_title"])}</h2></div>', unsafe_allow_html=True)
    st.markdown('<div class="w-more">' + "".join(
        f'<div class="wm-card"><div class="wm-art">{_ART[k]()}</div><h4>{esc(t)}</h4><p>{esc(d)}</p></div>'
        for k, t, d in L["w_more"]) + "</div>", unsafe_allow_html=True)

    with _keyed("w_end"):
        a, b_ = st.columns([2.2, 1], vertical_alignment="center") if _ST_VER >= (1, 36) else st.columns([2.2, 1])
        a.markdown(f'<div class="cta-copy"><h3>{esc(L["w_end_title"])}</h3><p>{esc(L["w_end_sub"])}</p></div>',
                   unsafe_allow_html=True)
        b_.button(L["w_begin"], type="primary", key="w_begin2", on_click=_to_stage, args=("info",), **STRETCH)


def page_info() -> None:
    """Step 2 of the story: who are we helping, then the matching details form."""
    st.button(L["i_back"], key="i_back", on_click=_to_stage, args=("welcome",))
    st.markdown(f'<div class="sec-head i-head"><h2>{esc(L["i_title"])}</h2><p>{esc(L["i_sub"])}</p></div>',
                unsafe_allow_html=True)
    mode = st.session_state.info_mode
    cols = st.columns(2, gap="medium")
    for col, m, t, d, ico in ((cols[0], "citizen", L["i_patient"], L["i_patient_sub"], "users"),
                              (cols[1], "asha", L["i_asha"], L["i_asha_sub"], "shield")):
        with col:
            with _keyed(f"choice_{m}{'_on' if m == mode else ''}"):
                st.markdown(f'<div class="choice"><div class="feat-ico">{icon(ico, 24)}</div>'
                            f'<div><h4>{esc(t)}</h4><p>{esc(d)}</p></div></div>', unsafe_allow_html=True)
                st.button(L["i_selected"] if m == mode else L["i_choose"], key=f"pick_{m}", on_click=_choose_info, args=(m,),
                          type="primary" if m == mode else "secondary")
    patient_form(mode)


def _close_tour() -> None:
    st.session_state.tour_step, st.session_state.tour_seen = None, True


if hasattr(st, "dialog"):
    try:  # Streamlit >= 1.47: closing the box with X / Esc also ends the tour
        _dialog = st.dialog("ArogyaDisha · Quick guide / त्वरित गाइड", width="medium", on_dismiss=_close_tour)
    except TypeError:
        _dialog = st.dialog("ArogyaDisha · Quick guide / त्वरित गाइड")

    @_dialog
    def _tour_dialog() -> None:
        steps = L["tour"]
        i = min(st.session_state.tour_step or 0, len(steps) - 1)
        title, body = steps[i]
        dots = "".join(f'<span class="{"on" if j == i else ""}"></span>' for j in range(len(steps)))
        st.markdown(f'<div class="tour"><div class="tour-dots">{dots}</div><h3>{esc(title)}</h3>'
                    f'<p>{esc(body)}</p><div class="tour-count">{i + 1} / {len(steps)}</div></div>',
                    unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        if i > 0 and c1.button(L["tour_back"], key="tour_back"):
            st.session_state.tour_step = i - 1
            st.rerun()
        if c2.button(L["tour_skip"], key="tour_skip"):
            st.session_state.tour_step, st.session_state.tour_seen = None, True
            st.rerun()
        last = i == len(steps) - 1
        if c3.button(L["tour_done"] if last else L["tour_next"], key="tour_next", type="primary"):
            st.session_state.tour_step = None if last else i + 1
            st.session_state.tour_seen = st.session_state.tour_seen or last
            st.rerun()


def page_about() -> None:
    st.markdown(f'<div class="page-head"><h2>{esc(L["about_title"])}</h2></div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="card"><h3>What it is</h3><p>ArogyaDisha is a hackathon prototype for the BharatGen Embeddathon '
        f'(Techfest 2026, IIT Bombay). It routes citizens to the right hospital OPD from symptoms written in any Indian '
        f'language, and explains lab-report terms in nine languages.</p></div>'
        f'<div class="card"><h3>Single-model rule</h3><p>The only AI model is <code>bharatgenai/Param2-Embedding-1.4B</code>. '
        f'Every API request goes through one function, <code>embedder.Param2Embedder._post_embeddings</code>. Everything '
        f'after embedding is deterministic: cosine similarity, fixed thresholds (red flag {THRESHOLDS["param2"]["red_flag"]}, amber caution {THRESHOLDS["param2"].get("caution")}, '
        f'abstain {THRESHOLDS["param2"]["abstain"]}, margin {THRESHOLDS["param2"]["margin"]}), keyword safety and colloquial-phrase rules and simple age rules. No text is generated.</p></div>'
        f'<div class="card"><h3>ASHA worker mode</h3><p>A front-line health worker can enter a patient\'s details and '
        f'symptoms and download a bilingual (English + Hindi) referral slip with the suggested OPD, red flags and a '
        f'disclaimer. The slip is generated from fixed templates in the browser session; nothing is stored.</p></div>'
        f'<div class="card"><h3>Your privacy</h3><p>Name, age and location are kept only in this browser session to apply '
        f'age rules and fill your pre-visit summary. They are never saved to disk and never sent to the embedding API: '
        f'only the symptom or lab text is embedded.</p></div>'
        f'<div class="card"><h3>Content status</h3><p>Clinical guidance paraphrases public NHM / ICMR / MoHFW programme '
        f'material and is a draft pending clinician review; translations need native-speaker review. PM-JAY covers '
        f'hospitalisation at empanelled hospitals, not routine OPD visits.</p></div>', unsafe_allow_html=True)


def render_footer() -> None:
    if st.session_state.get("stage") == "app":
        st.button(L["replay"], key="replay_story", on_click=_to_stage, args=("welcome",))
    st.markdown(
        f'<div class="site-footer"><div class="cols">'
        f'<div><h5>{esc(L["f_col1"])} · आरोग्य-दिशा</h5><p>{esc(L["f_tagline"])}</p></div>'
        f'<div><h5>{esc(L["f_col2"])}</h5><ul>'
        f'<li>🚑 Ambulance: <a href="tel:108">108</a></li><li>🆘 Emergency: <a href="tel:112">112</a></li>'
        f'<li>🧠 Tele-MANAS: <a href="tel:14416">14416</a></li></ul></div>'
        f'<div><h5>{esc(L["f_col3"])}</h5><p>{esc(L["f_tech"])}</p></div></div>'
        f'<div class="legal">⚠️ {L["footer"]}</div></div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
ROUTES = {"home": page_home, "triage": page_triage, "asha": page_asha, "lab": page_lab, "bench": page_benchmark, "about": page_about}
if st.session_state.stage == "welcome":
    page_welcome()
elif st.session_state.stage == "info":
    page_info()
else:
    ROUTES.get(st.session_state.page, page_home)()
    if st.session_state.tour_step is not None and hasattr(st, "dialog"):
        _tour_dialog()
render_footer()
