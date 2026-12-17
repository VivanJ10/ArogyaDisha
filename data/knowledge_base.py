"""
ArogyaDisha (आरोग्य-दिशा) — curated knowledge base.

All records here are plain Python data. They are embedded ONCE by
``build_index.py`` using bharatgenai/Param2-Embedding-1.4B (documents are
embedded WITHOUT an instruction; queries are embedded WITH one) and the
resulting vectors are frozen into ``data/vector_index.npz``.

IMPORTANT — CONTENT STATUS
--------------------------
The clinical text below is a hackathon DEMO draft, written to align with
publicly known NHM / ICMR / MoHFW programme guidance (e.g. NTEP, NP-NCD,
Anemia Mukt Bharat, Tele-MANAS, PM National Dialysis Programme). It has NOT
been reviewed by a clinician, and the regional-language translations have
NOT been reviewed by native speakers. Every record therefore carries
``verification_status = "draft_pending_clinician_review"``. The UI only
shows a "VERIFIED" badge for records whose status is changed to
``"verified"`` after a qualified reviewer signs off.

PM-JAY facts encoded here are deliberately general: Ayushman Bharat PM-JAY
covers secondary and tertiary care HOSPITALISATION (up to Rs 5 lakh per
family per year) at empanelled hospitals. Routine OPD consultation is not a
PM-JAY benefit. No package codes or prices are asserted.
"""

from __future__ import annotations

import re

DRAFT = "draft_pending_clinician_review"

# Output languages for the lab-report decoder (Module 2)
LAB_LANGUAGES = {
    "en": "English",
    "hi": "हिन्दी (Hindi)",
    "mr": "मराठी (Marathi)",
    "ta": "தமிழ் (Tamil)",
    "bn": "বাংলা (Bengali)",
    "te": "తెలుగు (Telugu)",
    "gu": "ગુજરાતી (Gujarati)",
    "kn": "ಕನ್ನಡ (Kannada)",
    "ml": "മലയാളം (Malayalam)",
}

# Query languages in the benchmark / sample pills
QUERY_LANGUAGES = {
    "hi": "Hindi",
    "ta": "Tamil",
    "mr": "Marathi",
    "bn": "Bengali",
    "te": "Telugu",
    "hinglish": "Hinglish",
}

# ---------------------------------------------------------------------------
# 1. RED FLAGS — 12 acute emergency patterns (Module 1, Step 1)
# ---------------------------------------------------------------------------
# ``text`` is what gets embedded (multilingual pattern description).
# ``keywords`` drive a deterministic, rule-based safety net that fires even if
# the cosine score is below threshold (pure substring match, no model).

RED_FLAGS = [
    {
        "id": "rf_heart_attack",
        "title_en": "Possible heart attack",
        "title_hi": "संभावित दिल का दौरा",
        "text": (
            "Severe chest pain or chest pressure spreading to the left arm, jaw or back, with sweating, "
            "breathlessness or vomiting. सीने में तेज़ दर्द जो बाएं हाथ या जबड़े तक जाए, पसीना आना। "
            "seene mein tez dard, pasina, ghabrahat. நெஞ்சு வலி இடது கைக்கு பரவுதல், வியர்வை. "
            "বুকে তীব্র ব্যথা বাঁ হাতে ছড়াচ্ছে, ঘাম. ఛాతీలో తీవ్రమైన నొప్పి ఎడమ చేతికి పాకడం, చెమట. "
            "छातीत तीव्र वेदना डाव्या हातापर्यंत, घाम."
        ),
        "keywords": [
            "severe chest pain", "chest pain spreading", "सीने में तेज़ दर्द", "सीने में तेज दर्द",
            "seene mein tez dard", "seene me tez dard", "छातीत तीव्र", "বুকে তীব্র ব্যথা",
            "ఛాతీలో తీవ్రమైన నొప్పి", "நெஞ்சு வலி இடது",
        ],
        "action_en": "Possible heart attack. Call 108/112 now. Do not walk or drive yourself. Go to the nearest Emergency/Casualty with ECG facility.",
        "action_hi": "संभावित हार्ट अटैक। तुरंत 108/112 पर कॉल करें। खुद चलकर या गाड़ी चलाकर न जाएं। ईसीजी सुविधा वाले नज़दीकी आपातकालीन विभाग जाएं।",
    },
    {
        "id": "rf_stroke",
        "title_en": "Possible stroke (paralysis)",
        "title_hi": "संभावित लकवा / स्ट्रोक",
        "text": (
            "Sudden weakness or numbness of face, arm or leg on one side, face drooping, slurred speech, "
            "sudden loss of vision or balance. अचानक एक तरफ लकवा, मुंह टेढ़ा होना, बोलने में दिक्कत। "
            "achanak lakwa, munh tedha, bolne mein dikkat. திடீர் பக்கவாதம், முகம் கோணுதல். "
            "হঠাৎ এক দিক অবশ, মুখ বেঁকে যাওয়া. అకస్మాత్తుగా ఒక వైపు పక్షవాతం, మూతి వంకర. "
            "अचानक एका बाजूला लकवा, तोंड वाकडे."
        ),
        "keywords": [
            "face drooping", "slurred speech", "लकवा", "मुंह टेढ़ा", "lakwa", "munh tedha",
            "पक्षाघात", "பக்கவாதம்", "পক্ষাঘাত", "పక్షవాతం",
        ],
        "action_en": "Possible stroke. Every minute matters: call 108/112 and go to a hospital with CT scan facility within the first few hours.",
        "action_hi": "संभावित स्ट्रोक। हर मिनट कीमती है: 108/112 पर कॉल करें और कुछ ही घंटों में सीटी स्कैन सुविधा वाले अस्पताल पहुंचें।",
    },
    {
        "id": "rf_breathing",
        "title_en": "Severe breathing difficulty",
        "title_hi": "सांस लेने में गंभीर तकलीफ",
        "text": (
            "Severe difficulty in breathing at rest, unable to speak full sentences, bluish lips, gasping. "
            "आराम करते हुए भी सांस नहीं आ रही, होंठ नीले। saans nahi aa rahi, hont neele. "
            "ஓய்வில் கூட மூச்சு விட முடியவில்லை. বিশ্রামেও শ্বাস নিতে পারছি না. "
            "విశ్రాంతిలో కూడా ఊపిరి ఆడటం లేదు. विश्रांतीतही श्वास घेता येत नाही."
        ),
        "keywords": [
            "can't breathe", "cannot breathe", "सांस नहीं आ रही", "saans nahi aa rahi", "hont neele",
            "होंठ नीले", "श्वास घेता येत नाही", "மூச்சு விட முடியவில்லை", "শ্বাস নিতে পারছি না", "ఊపిరి ఆడటం లేదు",
        ],
        "action_en": "Severe breathlessness. Sit upright, call 108/112 and go to Emergency immediately for oxygen support.",
        "action_hi": "गंभीर सांस फूलना। सीधे बैठें, 108/112 पर कॉल करें और ऑक्सीजन के लिए तुरंत आपातकालीन विभाग जाएं।",
    },
    {
        "id": "rf_unconscious_seizure",
        "title_en": "Unconsciousness or continuous fits",
        "title_hi": "बेहोशी या लगातार दौरे",
        "text": (
            "Person is unconscious, not responding, or having a fit (seizure) lasting more than 5 minutes "
            "or repeated fits without waking. बेहोश है, जवाब नहीं दे रहा, लगातार दौरे पड़ रहे हैं। "
            "behosh ho gaya, daure ruk nahi rahe. சுயநினைவு இல்லை, தொடர் வலிப்பு. "
            "অজ্ঞান, খিঁচুনি থামছে না. స్పృహ లేదు, ఆగని మూర్ఛ. बेशुद्ध, सतत फिट."
        ),
        "keywords": [
            "unconscious", "not responding", "बेहोश", "behosh", "बेशुद्ध", "daure ruk nahi",
            "சுயநினைவு இல்லை", "অজ্ঞান", "స్పృహ లేదు",
        ],
        "action_en": "Medical emergency. Turn the person on their side, do not put anything in the mouth, call 108/112 now.",
        "action_hi": "आपात स्थिति। व्यक्ति को करवट लिटाएं, मुंह में कुछ न डालें, तुरंत 108/112 पर कॉल करें।",
    },
    {
        "id": "rf_bleeding",
        "title_en": "Heavy bleeding / vomiting blood",
        "title_hi": "भारी रक्तस्राव / खून की उल्टी",
        "text": (
            "Heavy uncontrolled bleeding, vomiting blood, black tarry stools, coughing large amounts of blood. "
            "खून की उल्टी, काला मल, रुक न रहा खून। khoon ki ulti, kala potty. இரத்த வாந்தி. "
            "রক্ত বমি. రక్తపు వాంతి. रक्ताची उलटी."
        ),
        "keywords": [
            "vomiting blood", "खून की उल्टी", "khoon ki ulti", "रक्ताची उलटी", "இரத்த வாந்தி",
            "রক্ত বমি", "రక్తపు వాంతి", "black tarry stool",
        ],
        "action_en": "Possible internal bleeding. Lie down, call 108/112 and go to Emergency immediately.",
        "action_hi": "संभावित अंदरूनी रक्तस्राव। लेट जाएं, 108/112 पर कॉल करें और तुरंत आपातकालीन विभाग जाएं।",
    },
    {
        "id": "rf_snakebite_poison",
        "title_en": "Snake bite or poisoning",
        "title_hi": "सांप का काटना या ज़हर",
        "text": (
            "Snake bite, scorpion sting, or swallowing pesticide, poison, kerosene or excess tablets. "
            "सांप ने काटा, कीटनाशक या ज़हर पी लिया। saanp ne kaata, zeher kha liya. பாம்பு கடி, பூச்சிக்கொல்லி குடித்தல். "
            "সাপে কেটেছে, বিষ খেয়েছে. పాము కాటు, పురుగుమందు తాగడం. साप चावला, विष प्यायले."
        ),
        "keywords": [
            "snake bite", "snakebite", "pesticide", "poison", "सांप", "saanp", "ज़हर", "zeher", "zehar",
            "कीटनाशक", "साप चावला", "விஷம்", "பாம்பு", "সাপে", "বিষ", "పాము", "పురుగుమందు",
        ],
        "action_en": "Keep the person still, do not cut or suck the wound, no tight tourniquet. Call 108/112 and go to a hospital with anti-snake venom.",
        "action_hi": "व्यक्ति को स्थिर रखें, घाव को न काटें न चूसें, कसकर पट्टी न बांधें। 108/112 पर कॉल करें, एंटी-स्नेक वेनम वाले अस्पताल जाएं।",
    },
    {
        "id": "rf_head_injury_trauma",
        "title_en": "Head injury or major accident",
        "title_hi": "सिर में चोट या बड़ी दुर्घटना",
        "text": (
            "Road accident or fall with head injury, vomiting after head injury, confusion, bleeding from ear or nose, "
            "suspected broken neck. सिर पर चोट के बाद उल्टी, भ्रम। accident ke baad sir mein chot. "
            "தலையில் அடி பட்டு வாந்தி. মাথায় আঘাতের পর বমি. తలకు గాయం తర్వాత వాంతులు. डोक्याला मार लागून उलटी."
        ),
        "keywords": [
            "head injury", "road accident", "सिर में चोट", "sir mein chot", "accident", "दुर्घटना",
            "डोक्याला मार", "தலையில் அடி", "মাথায় আঘাত", "తలకు గాయం",
        ],
        "action_en": "Do not move the neck. Call 108/112 for an ambulance; go to a trauma centre / Emergency.",
        "action_hi": "गर्दन को न हिलाएं। एम्बुलेंस के लिए 108/112 पर कॉल करें; ट्रॉमा सेंटर / आपातकालीन विभाग जाएं।",
    },
    {
        "id": "rf_pregnancy_danger",
        "title_en": "Pregnancy danger sign",
        "title_hi": "गर्भावस्था में खतरे का संकेत",
        "text": (
            "Pregnant woman with vaginal bleeding, fits, severe headache with blurred vision, severe abdominal pain, "
            "leaking water or baby not moving. गर्भावस्था में खून आना, दौरे, बच्चे का हिलना बंद। "
            "pregnancy mein bleeding. கர்ப்ப காலத்தில் இரத்தப்போக்கு. গর্ভাবস্থায় রক্তপাত. "
            "గర్భంలో రక్తస్రావం. गरोदरपणात रक्तस्राव."
        ),
        "keywords": [
            "pregnant and bleeding", "pregnancy mein bleeding", "गर्भावस्था में खून", "baby not moving",
            "बच्चे का हिलना बंद", "गरोदरपणात रक्तस्राव", "கர்ப்ப காலத்தில் இரத்தப்போக்கு", "গর্ভাবস্থায় রক্তপাত", "గర్భంలో రక్తస్రావం",
        ],
        "action_en": "Pregnancy emergency. Call 108 (free ambulance under JSSK) and go to the nearest hospital labour room / FRU now.",
        "action_hi": "गर्भावस्था आपातकाल। 108 (JSSK के तहत निःशुल्क एम्बुलेंस) पर कॉल करें और तुरंत नज़दीकी अस्पताल के लेबर रूम जाएं।",
    },
    {
        "id": "rf_child_danger",
        "title_en": "Danger signs in a child",
        "title_hi": "बच्चे में खतरे के लक्षण",
        "text": (
            "Child unable to drink or breastfeed, vomits everything, has convulsions, is very sleepy or difficult to wake, "
            "very fast breathing or chest indrawing. बच्चा दूध नहीं पी रहा, सुस्त है, सांस बहुत तेज़। "
            "bachcha bilkul doodh nahi pee raha, sust hai. குழந்தை பால் குடிக்கவில்லை, மயக்கம். "
            "শিশু একেবারে নিস্তেজ. పాప చాలా నీరసంగా ఉంది. बाळ अजिबात दूध पीत नाही, सुस्त."
        ),
        "keywords": [
            "chest indrawing", "बच्चा सुस्त", "bachcha sust", "bilkul doodh nahi", "बाळ सुस्त",
            "শিশু নিস্তেজ", "చాలా నీరసంగా",
        ],
        "action_en": "Child danger sign (IMNCI). Take the child to the nearest hospital Emergency / SNCU now; call 108.",
        "action_hi": "बच्चे में खतरे का संकेत। बच्चे को तुरंत नज़दीकी अस्पताल के आपातकालीन विभाग ले जाएं; 108 पर कॉल करें।",
    },
    {
        "id": "rf_dengue_warning",
        "title_en": "Dengue / fever warning signs",
        "title_hi": "डेंगू / बुखार के चेतावनी संकेत",
        "text": (
            "Fever with bleeding gums or nose, red spots, severe abdominal pain, persistent vomiting, cold clammy skin, "
            "restlessness or very low urine. बुखार के साथ मसूड़ों से खून, लगातार उल्टी, ठंडा पसीना। "
            "bukhar ke saath masoodon se khoon. காய்ச்சலுடன் ஈறுகளில் இரத்தம். জ্বরের সঙ্গে মাড়ি থেকে রক্ত. "
            "జ్వరంతో పాటు చిగుళ్ల నుండి రక్తం. तापासोबत हिरड्यांतून रक्त."
        ),
        "keywords": [
            "fever with bleeding", "बुखार के साथ मसूड़ों से खून", "masoodon se khoon", "cold clammy",
        ],
        "action_en": "Possible severe dengue. Go to hospital Emergency now for platelet count and IV fluids. Avoid painkillers like ibuprofen/aspirin.",
        "action_hi": "संभावित गंभीर डेंगू। प्लेटलेट जांच और ड्रिप के लिए तुरंत अस्पताल जाएं। आइबुप्रोफेन/एस्पिरिन जैसी दर्द की दवा न लें।",
    },
    {
        "id": "rf_self_harm",
        "title_en": "Thoughts of suicide or self-harm",
        "title_hi": "आत्महत्या या खुद को नुकसान पहुंचाने के विचार",
        "text": (
            "Thoughts of ending life, suicide, self-harm, feeling there is no reason to live. "
            "मरने का मन करता है, आत्महत्या के विचार। jeene ka mann nahi, marna chahta hoon. "
            "தற்கொலை எண்ணம். আত্মহত্যার চিন্তা. ఆత్మహత్య ఆలోచనలు. आत्महत्येचे विचार."
        ),
        "keywords": [
            "suicide", "kill myself", "end my life", "self harm", "आत्महत्या", "मरने का मन", "marna chahta",
            "marna chahti", "jeene ka mann nahi", "आत्महत्येचे", "தற்கொலை", "আত্মহত্যা", "ఆత్మహత్య",
        ],
        "action_en": "You are not alone. Call Tele-MANAS 14416 (free, 24x7, many languages) or 112 now, and stay with someone you trust.",
        "action_hi": "आप अकेले नहीं हैं। अभी टेली-मानस 14416 (निःशुल्क, 24x7) या 112 पर कॉल करें, और किसी भरोसेमंद व्यक्ति के साथ रहें।",
    },
    {
        "id": "rf_anaphylaxis",
        "title_en": "Severe allergic reaction",
        "title_hi": "गंभीर एलर्जी प्रतिक्रिया",
        "text": (
            "Sudden swelling of face, lips or throat, difficulty swallowing or breathing, widespread hives after an "
            "injection, medicine, food or insect sting. दवा या कीड़े के काटने के बाद चेहरा और गला सूजना। "
            "injection ke baad chehra sooj gaya. முகம் தொண்டை வீக்கம். মুখ ও গলা ফুলে যাওয়া. "
            "ముఖం గొంతు వాపు. चेहरा व घसा सुजणे."
        ),
        "keywords": [
            "throat swelling", "lips swelling", "गला सूज", "chehra sooj", "gala sooj", "घसा सुज",
            "தொண்டை வீக்கம்", "গলা ফুলে", "గొంతు వాపు",
        ],
        "action_en": "Possible anaphylaxis. Call 108/112 and reach Emergency immediately; it needs an adrenaline injection.",
        "action_hi": "संभावित एनाफिलेक्सिस। 108/112 पर कॉल करें और तुरंत आपातकालीन विभाग पहुंचें; एड्रेनालिन इंजेक्शन की ज़रूरत होती है।",
    },
]

# ---------------------------------------------------------------------------
# 2. OPD DEPARTMENTS — 18 standard government-hospital OPDs
# ---------------------------------------------------------------------------

OPD_DEPARTMENTS = [
    {
        "id": "opd_cardiology",
        "names": {
            "en": "Cardiology", "hi": "हृदय रोग (कार्डियोलॉजी)", "mr": "हृदयरोग (कार्डिओलॉजी)",
            "ta": "இதயவியல்", "bn": "হৃদরোগ (কার্ডিওলজি)", "te": "హృద్రోగ విభాగం (కార్డియాలజీ)",
            "gu": "હૃદય રોગ (કાર્ડિયોલોજી)", "kn": "ಹೃದ್ರೋಗ (ಕಾರ್ಡಿಯಾಲಜಿ)", "ml": "ഹൃദ്രോഗ വിഭാഗം (കാർഡിയോളജി)",
        },
        "symptoms_en": "chest pain on exertion, palpitations, breathlessness on walking, swelling of feet, high blood pressure, irregular heartbeat",
        "descriptors": {
            "hi": "सीने में दर्द, दिल की धड़कन तेज़, चलने पर सांस फूलना, पैरों में सूजन, हाई बीपी",
            "mr": "छातीत दुखणे, धडधड, चालताना दम लागणे, पायांना सूज, उच्च रक्तदाब",
            "ta": "நெஞ்சு வலி, படபடப்பு, நடக்கும்போது மூச்சு வாங்குதல், கால் வீக்கம், உயர் இரத்த அழுத்தம்",
            "bn": "বুকে ব্যথা, বুক ধড়ফড়, হাঁটলে শ্বাসকষ্ট, পা ফোলা, উচ্চ রক্তচাপ",
            "te": "ఛాతీ నొప్పి, గుండె దడ, నడిస్తే ఆయాసం, కాళ్ల వాపు, అధిక రక్తపోటు",
            "hinglish": "seene mein dard, dil ki dhadkan tez, chalne par saans phoolna, pairon mein sujan, BP high",
        },
    },
    {
        "id": "opd_gastroenterology",
        "names": {
            "en": "Gastroenterology", "hi": "पेट एवं लिवर रोग (गैस्ट्रोएंटेरोलॉजी)", "mr": "पोट व यकृत विकार (गॅस्ट्रोएंटेरोलॉजी)",
            "ta": "இரைப்பை குடலியல்", "bn": "পেট ও লিভার রোগ (গ্যাস্ট্রোএন্টারোলজি)", "te": "జీర్ణకోశ వ్యాధులు (గ్యాస్ట్రోఎంటరాలజీ)",
            "gu": "પેટ અને લીવર રોગ (ગેસ્ટ્રોએન્ટરોલોજી)", "kn": "ಜಠರ ಮತ್ತು ಯಕೃತ್ ರೋಗ (ಗ್ಯಾಸ್ಟ್ರೋಎಂಟರಾಲಜಿ)", "ml": "ഉദര-കരൾ രോഗ വിഭാഗം (ഗ്യാസ്ട്രോഎന്ററോളജി)",
        },
        "symptoms_en": "stomach pain, acidity, heartburn, vomiting, loose motions, constipation, jaundice, yellow eyes, blood in stool, liver problems",
        "descriptors": {
            "hi": "पेट दर्द, एसिडिटी, सीने में जलन, उल्टी, दस्त, कब्ज़, पीलिया, आँखें पीली",
            "mr": "पोटदुखी, ऍसिडिटी, छातीत जळजळ, उलटी, जुलाब, बद्धकोष्ठता, कावीळ",
            "ta": "வயிற்று வலி, அசிடிட்டி, நெஞ்செரிச்சல், வாந்தி, வயிற்றுப்போக்கு, மலச்சிக்கல், மஞ்சள் காமாலை",
            "bn": "পেট ব্যথা, অম্বল, বুক জ্বালা, বমি, পাতলা পায়খানা, কোষ্ঠকাঠিন্য, জন্ডিস",
            "te": "కడుపు నొప్పి, ఎసిడిటీ, గుండెల్లో మంట, వాంతులు, విరేచనాలు, మలబద్ధకం, కామెర్లు",
            "hinglish": "pet dard, acidity, khatte dakar, ulti, loose motion, kabz, piliya",
        },
    },
    {
        "id": "opd_ophthalmology",
        "names": {
            "en": "Ophthalmology (Eye)", "hi": "नेत्र रोग", "mr": "नेत्ररोग", "ta": "கண் மருத்துவம்",
            "bn": "চক্ষু বিভাগ", "te": "కంటి విభాగం", "gu": "આંખ વિભાગ", "kn": "ನೇತ್ರ ವಿಭಾಗ", "ml": "നേത്ര വിഭാഗം",
        },
        "symptoms_en": "blurred vision, red eyes, watering, eye pain, cloudy vision, difficulty reading, cataract",
        "descriptors": {
            "hi": "धुंधला दिखना, आँखें लाल, आँखों से पानी, आँख में दर्द, मोतियाबिंद",
            "mr": "अंधुक दिसणे, डोळे लाल, डोळ्यांतून पाणी, डोळा दुखणे, मोतीबिंदू",
            "ta": "மங்கலான பார்வை, கண் சிவப்பு, கண்ணில் நீர் வடிதல், கண் வலி, கண்புரை",
            "bn": "ঝাপসা দেখা, চোখ লাল, চোখ দিয়ে জল পড়া, চোখে ব্যথা, ছানি",
            "te": "మసకగా కనిపించడం, కళ్ళు ఎర్రబడటం, కళ్ళ నుండి నీరు, కంటి నొప్పి, శుక్లం",
            "hinglish": "dhundhla dikhna, aankh laal, aankh se paani, aankh mein dard, motiyabind",
        },
    },
    {
        "id": "opd_orthopedics",
        "names": {
            "en": "Orthopaedics (Bone & Joint)", "hi": "हड्डी रोग (ऑर्थोपेडिक्स)", "mr": "अस्थिरोग (ऑर्थोपेडिक्स)",
            "ta": "எலும்பியல்", "bn": "অস্থি বিভাগ (অর্থোপেডিক্স)", "te": "ఎముకల విభాగం (ఆర్థోపెడిక్స్)",
            "gu": "હાડકાં વિભાગ (ઓર્થોપેડિક્સ)", "kn": "ಮೂಳೆ ವಿಭಾಗ (ಆರ್ಥೋಪೆಡಿಕ್ಸ್)", "ml": "അസ്ഥിരോഗ വിഭാഗം (ഓർത്തോപീഡിക്സ്)",
        },
        "symptoms_en": "joint pain, knee pain, back pain, neck pain, fracture, bone injury, swelling of joints, difficulty walking",
        "descriptors": {
            "hi": "जोड़ों का दर्द, घुटने का दर्द, कमर दर्द, गर्दन दर्द, हड्डी टूटना",
            "mr": "सांधेदुखी, गुडघेदुखी, कंबरदुखी, मानदुखी, हाड मोडणे",
            "ta": "மூட்டு வலி, முழங்கால் வலி, முதுகு வலி, கழுத்து வலி, எலும்பு முறிவு",
            "bn": "গাঁটে ব্যথা, হাঁটুতে ব্যথা, কোমরে ব্যথা, ঘাড়ে ব্যথা, হাড় ভাঙা",
            "te": "కీళ్ల నొప్పులు, మోకాలి నొప్పి, నడుము నొప్పి, మెడ నొప్పి, ఎముక విరగడం",
            "hinglish": "jodon mein dard, ghutne ka dard, kamar dard, gardan dard, haddi tooti",
        },
    },
    {
        "id": "opd_dermatology",
        "names": {
            "en": "Dermatology (Skin)", "hi": "त्वचा रोग", "mr": "त्वचारोग", "ta": "தோல் மருத்துவம்",
            "bn": "চর্মরোগ বিভাগ", "te": "చర్మ వ్యాధుల విభాగం", "gu": "ચામડીના રોગ", "kn": "ಚರ್ಮರೋಗ ವಿಭಾಗ", "ml": "ത്വക്‌രോഗ വിഭാഗം",
        },
        "symptoms_en": "itching, rash, ring-shaped patches, pimples, white patches, hair fall, skin allergy, fungal infection",
        "descriptors": {
            "hi": "खुजली, चकत्ते, दाद, मुंहासे, सफेद दाग, बाल झड़ना",
            "mr": "खाज, पुरळ, गजकर्ण, मुरुम, पांढरे डाग, केस गळणे",
            "ta": "அரிப்பு, தோல் தடிப்பு, படர்தாமரை, பருக்கள், வெள்ளை புள்ளிகள், முடி உதிர்தல்",
            "bn": "চুলকানি, ফুসকুড়ি, দাদ, ব্রণ, সাদা দাগ, চুল পড়া",
            "te": "దురద, దద్దుర్లు, తామర, మొటిమలు, తెల్ల మచ్చలు, జుట్టు రాలడం",
            "hinglish": "khujli, rashes, daad, pimples, safed daag, baal jhadna",
        },
    },
    {
        "id": "opd_pulmonology",
        "names": {
            "en": "Pulmonology (Chest & TB)", "hi": "छाती एवं टीबी रोग", "mr": "छाती व क्षयरोग",
            "ta": "நுரையீரல் மற்றும் காசநோய் பிரிவு", "bn": "বক্ষ ও যক্ষ্মা বিভাগ", "te": "ఛాతీ మరియు క్షయ విభాగం",
            "gu": "છાતી અને ટીબી વિભાગ", "kn": "ಎದೆ ಮತ್ತು ಕ್ಷಯ ವಿಭಾಗ", "ml": "നെഞ്ച്-ക്ഷയരോഗ വിഭാഗം",
        },
        "symptoms_en": "cough for more than two weeks, blood in sputum, wheezing, breathlessness, chest tightness, night sweats, weight loss",
        "descriptors": {
            "hi": "दो हफ्ते से ज़्यादा खांसी, बलगम में खून, सांस फूलना, सीटी जैसी आवाज़",
            "mr": "दोन आठवड्यांपेक्षा जास्त खोकला, बेडक्यात रक्त, दम लागणे, धाप",
            "ta": "இரண்டு வாரத்திற்கு மேல் இருமல், சளியில் இரத்தம், மூச்சுத்திணறல், இழுப்பு",
            "bn": "দুই সপ্তাহের বেশি কাশি, কফে রক্ত, শ্বাসকষ্ট, হাঁপানি",
            "te": "రెండు వారాలకు మించి దగ్గు, కఫంలో రక్తం, ఆయాసం, ఉబ్బసం",
            "hinglish": "do hafte se khansi, balgam mein khoon, saans phoolna, seeti ki awaaz",
        },
    },
    {
        "id": "opd_neurology",
        "names": {
            "en": "Neurology", "hi": "तंत्रिका रोग (न्यूरोलॉजी)", "mr": "मज्जासंस्था विकार (न्यूरोलॉजी)",
            "ta": "நரம்பியல்", "bn": "স্নায়ুরোগ বিভাগ (নিউরোলজি)", "te": "నరాల వ్యాధుల విభాగం (న్యూరాలజీ)",
            "gu": "ન્યુરોલોજી (મગજ અને ચેતા રોગ)", "kn": "ನರರೋಗ ವಿಭಾಗ (ನ್ಯೂರಾಲಜಿ)", "ml": "ന്യൂറോളജി (നാഡീരോഗ വിഭാഗം)",
        },
        "symptoms_en": "severe headache, migraine, fits, seizures, numbness, tingling, weakness of limbs, dizziness, memory loss, tremors",
        "descriptors": {
            "hi": "तेज़ सिरदर्द, माइग्रेन, दौरे पड़ना, सुन्नपन, झुनझुनी, चक्कर",
            "mr": "तीव्र डोकेदुखी, अर्धशिशी, फिट येणे, बधिरपणा, मुंग्या येणे, चक्कर",
            "ta": "கடுமையான தலைவலி, ஒற்றைத் தலைவலி, வலிப்பு, மரத்துப்போதல், தலைச்சுற்றல்",
            "bn": "তীব্র মাথাব্যথা, মাইগ্রেন, খিঁচুনি, অসাড়তা, ঝিনঝিন, মাথা ঘোরা",
            "te": "తీవ్రమైన తలనొప్పి, మైగ్రేన్, మూర్ఛ, తిమ్మిర్లు, తల తిరగడం",
            "hinglish": "tez sir dard, migraine, daure padna, sunnpan, jhunjhuni, chakkar",
        },
    },
    {
        "id": "opd_ent",
        "names": {
            "en": "ENT (Ear, Nose & Throat)", "hi": "नाक, कान, गला (ईएनटी)", "mr": "कान, नाक, घसा (ईएनटी)",
            "ta": "காது, மூக்கு, தொண்டை", "bn": "নাক, কান, গলা (ইএনটি)", "te": "ముక్కు, చెవి, గొంతు (ఈఎన్‌టీ)",
            "gu": "કાન, નાક, ગળું (ઈએનટી)", "kn": "ಕಿವಿ, ಮೂಗು, ಗಂಟಲು (ಇಎನ್‌ಟಿ)", "ml": "ചെവി, മൂക്ക്, തൊണ്ട (ഇഎൻടി)",
        },
        "symptoms_en": "ear pain, ear discharge, hearing loss, sore throat, tonsils, blocked nose, sinus, nose bleed, hoarse voice",
        "descriptors": {
            "hi": "कान दर्द, कान बहना, कम सुनाई देना, गले में खराश, टॉन्सिल, नाक बंद",
            "mr": "कान दुखणे, कानातून पू, कमी ऐकू येणे, घसा खवखवणे, टॉन्सिल, नाक चोंदणे",
            "ta": "காது வலி, காதில் சீழ், காது கேளாமை, தொண்டை வலி, டான்சில், மூக்கடைப்பு",
            "bn": "কানে ব্যথা, কান দিয়ে পুঁজ, কম শোনা, গলা ব্যথা, টনসিল, নাক বন্ধ",
            "te": "చెవి నొప్పి, చెవి నుండి చీము, వినికిడి తగ్గడం, గొంతు నొప్పి, టాన్సిల్స్, ముక్కు దిబ్బడ",
            "hinglish": "kaan dard, kaan behna, kam sunai dena, gala kharab, tonsil, naak band",
        },
    },
    {
        "id": "opd_pediatrics",
        "names": {
            "en": "Paediatrics (Child Health)", "hi": "बाल रोग", "mr": "बालरोग", "ta": "குழந்தைகள் நலம்",
            "bn": "শিশু বিভাগ", "te": "పిల్లల విభాగం", "gu": "બાળ રોગ", "kn": "ಮಕ್ಕಳ ವಿಭಾಗ", "ml": "ശിശുരോഗ വിഭാഗം",
        },
        "symptoms_en": "child fever, baby not feeding well, child diarrhoea, child cough and cold, vaccination, poor growth in child, infant problems",
        "descriptors": {
            "hi": "बच्चे को बुखार, बच्चा ठीक से दूध नहीं पी रहा, बच्चे को दस्त, बच्चे को खांसी-ज़ुकाम, टीकाकरण",
            "mr": "मुलाला ताप, बाळ नीट दूध पीत नाही, मुलाला जुलाब, मुलाला सर्दी-खोकला, लसीकरण",
            "ta": "குழந்தைக்கு காய்ச்சல், குழந்தை சரியாக பால் குடிக்கவில்லை, குழந்தைக்கு வயிற்றுப்போக்கு, சளி இருமல், தடுப்பூசி",
            "bn": "বাচ্চার জ্বর, শিশু ঠিকমতো দুধ খাচ্ছে না, বাচ্চার পাতলা পায়খানা, সর্দি-কাশি, টিকা",
            "te": "పిల్లలకు జ్వరం, పాప సరిగా పాలు తాగడం లేదు, పిల్లలకు విరేచనాలు, జలుబు దగ్గు, టీకాలు",
            "hinglish": "bachche ko bukhar, baby theek se doodh nahi pee raha, bachche ko dast, sardi khansi, tikakaran",
        },
    },
    {
        "id": "opd_obgyn",
        "names": {
            "en": "Obstetrics & Gynaecology", "hi": "स्त्री एवं प्रसूति रोग", "mr": "स्त्रीरोग व प्रसूती",
            "ta": "மகப்பேறு மற்றும் மகளிர் நலம்", "bn": "স্ত্রীরোগ ও প্রসূতি", "te": "స్త్రీ వ్యాధులు మరియు ప్రసూతి",
            "gu": "સ્ત્રી રોગ અને પ્રસૂતિ", "kn": "ಸ್ತ್ರೀರೋಗ ಮತ್ತು ಪ್ರಸೂತಿ", "ml": "സ്ത്രീരോഗ-പ്രസവ വിഭാഗം",
        },
        "symptoms_en": "irregular periods, missed period, pregnancy check-up, white discharge, heavy menstrual bleeding, lower abdominal pain in women, infertility",
        "descriptors": {
            "hi": "अनियमित माहवारी, पीरियड्स नहीं आए, गर्भावस्था जांच, सफेद पानी, ज़्यादा रक्तस्राव",
            "mr": "अनियमित पाळी, पाळी चुकली, गर्भारपण तपासणी, अंगावरून पांढरे जाणे, जास्त रक्तस्राव",
            "ta": "ஒழுங்கற்ற மாதவிடாய், மாதவிடாய் தள்ளிப்போதல், கர்ப்ப பரிசோதனை, வெள்ளைப்படுதல், அதிக உதிரப்போக்கு",
            "bn": "অনিয়মিত মাসিক, মাসিক বন্ধ, গর্ভাবস্থার চেকআপ, সাদা স্রাব, অতিরিক্ত রক্তস্রাব",
            "te": "క్రమం తప్పిన నెలసరి, నెలసరి రాకపోవడం, గర్భ పరీక్ష, తెల్లబట్ట, అధిక రక్తస్రావం",
            "hinglish": "periods irregular, period miss, pregnancy checkup, safed paani, zyada bleeding",
        },
    },
    {
        "id": "opd_nephrology",
        "names": {
            "en": "Nephrology (Kidney)", "hi": "गुर्दा रोग (नेफ्रोलॉजी)", "mr": "मूत्रपिंड विकार (नेफ्रोलॉजी)",
            "ta": "சிறுநீரகவியல்", "bn": "কিডনি রোগ (নেফ্রোলজি)", "te": "మూత్రపిండాల విభాగం (నెఫ్రాలజీ)",
            "gu": "કિડની રોગ (નેફ્રોલોજી)", "kn": "ಮೂತ್ರಪಿಂಡ ವಿಭಾಗ (ನೆಫ್ರಾಲಜಿ)", "ml": "വൃക്കരോഗ വിഭാഗം (നെഫ്രോളജി)",
        },
        "symptoms_en": "swelling of face and feet, reduced urine, frothy urine, kidney failure, high creatinine, dialysis",
        "descriptors": {
            "hi": "चेहरे और पैरों में सूजन, पेशाब कम होना, झागदार पेशाब, किडनी खराब, डायलिसिस",
            "mr": "चेहऱ्यावर व पायांवर सूज, लघवी कमी होणे, फेसाळ लघवी, किडनी निकामी",
            "ta": "முகம் கால் வீக்கம், சிறுநீர் குறைதல், நுரையுடன் சிறுநீர், சிறுநீரக செயலிழப்பு",
            "bn": "মুখ ও পা ফোলা, প্রস্রাব কমে যাওয়া, ফেনাযুক্ত প্রস্রাব, কিডনি বিকল",
            "te": "ముఖం కాళ్ల వాపు, మూత్రం తగ్గడం, నురగతో మూత్రం, కిడ్నీ ఫెయిల్యూర్",
            "hinglish": "chehre aur pairon mein sujan, peshab kam, jhaag wala peshab, kidney kharab",
        },
    },
    {
        "id": "opd_urology",
        "names": {
            "en": "Urology", "hi": "मूत्र रोग (यूरोलॉजी)", "mr": "मूत्ररोग (युरोलॉजी)", "ta": "சிறுநீர்ப் பாதை மருத்துவம் (யூராலஜி)",
            "bn": "মূত্ররোগ (ইউরোলজি)", "te": "మూత్రనాళ విభాగం (యూరాలజీ)", "gu": "મૂત્ર રોગ (યુરોલોજી)",
            "kn": "ಮೂತ್ರಶಾಸ್ತ್ರ (ಯೂರಾಲಜಿ)", "ml": "മൂത്രരോഗ വിഭാഗം (യൂറോളജി)",
        },
        "symptoms_en": "burning urination, frequent urination, pain in flank radiating to groin, kidney stone, blood in urine, weak urine stream in elderly men, prostate",
        "descriptors": {
            "hi": "पेशाब में जलन, बार-बार पेशाब, पथरी का दर्द, पेशाब में खून, प्रोस्टेट",
            "mr": "लघवीला जळजळ, वारंवार लघवी, मुतखडा, लघवीत रक्त, प्रोस्टेट",
            "ta": "சிறுநீர் எரிச்சல், அடிக்கடி சிறுநீர், சிறுநீரகக் கல், சிறுநீரில் இரத்தம், புரோஸ்டேட்",
            "bn": "প্রস্রাবে জ্বালা, ঘন ঘন প্রস্রাব, কিডনিতে পাথর, প্রস্রাবে রক্ত, প্রোস্টেট",
            "te": "మూత్రంలో మంట, తరచుగా మూత్రం, కిడ్నీలో రాళ్లు, మూత్రంలో రక్తం, ప్రోస్టేట్",
            "hinglish": "peshab mein jalan, baar baar peshab, pathri, peshab mein khoon, prostate",
        },
    },
    {
        "id": "opd_endocrinology",
        "names": {
            "en": "Endocrinology (Diabetes & Thyroid)", "hi": "मधुमेह एवं थायराइड (एंडोक्राइनोलॉजी)", "mr": "मधुमेह व थायरॉईड (एंडोक्रिनोलॉजी)",
            "ta": "நீரிழிவு மற்றும் தைராய்டு பிரிவு", "bn": "ডায়াবেটিস ও থাইরয়েড বিভাগ", "te": "మధుమేహం మరియు థైరాయిడ్ విభాగం",
            "gu": "ડાયાબિટીસ અને થાઇરોઇડ વિભાગ", "kn": "ಮಧುಮೇಹ ಮತ್ತು ಥೈರಾಯ್ಡ್ ವಿಭಾಗ", "ml": "പ്രമേഹ-തൈറോയ്ഡ് വിഭാഗം",
        },
        "symptoms_en": "high blood sugar, diabetes, excessive thirst, frequent urination at night, weight gain, thyroid problem, neck swelling, hormone imbalance",
        "descriptors": {
            "hi": "शुगर, मधुमेह, ज़्यादा प्यास, रात में बार-बार पेशाब, थायराइड, वज़न बढ़ना",
            "mr": "साखर वाढणे, मधुमेह, जास्त तहान, थायरॉईड, वजन वाढणे",
            "ta": "சர்க்கரை நோய், அதிக தாகம், இரவில் அடிக்கடி சிறுநீர், தைராய்டு, எடை அதிகரிப்பு",
            "bn": "সুগার, ডায়াবেটিস, অতিরিক্ত তেষ্টা, থাইরয়েড, ওজন বাড়া",
            "te": "షుగర్, మధుమేహం, అధిక దాహం, థైరాయిడ్, బరువు పెరగడం",
            "hinglish": "sugar badh gaya, diabetes, bahut pyaas, thyroid, wazan badhna",
        },
    },
    {
        "id": "opd_psychiatry",
        "names": {
            "en": "Psychiatry (Mental Health)", "hi": "मानसिक स्वास्थ्य (मनोरोग)", "mr": "मानसिक आरोग्य (मानसोपचार)",
            "ta": "மனநலம்", "bn": "মানসিক স্বাস্থ্য বিভাগ", "te": "మానసిక ఆరోగ్య విభాగం",
            "gu": "માનસિક આરોગ્ય વિભાગ", "kn": "ಮಾನಸಿಕ ಆರೋಗ್ಯ ವಿಭಾಗ", "ml": "മാനസികാരോഗ്യ വിഭാഗം",
        },
        "symptoms_en": "sadness, low mood, loss of interest, sleeplessness, anxiety, panic, excessive worry, alcohol addiction, hearing voices, stress",
        "descriptors": {
            "hi": "उदासी, मन न लगना, नींद न आना, घबराहट, चिंता, नशे की लत, तनाव",
            "mr": "उदासी, मन न लागणे, झोप न येणे, अस्वस्थता, चिंता, व्यसन, ताण",
            "ta": "மனச்சோர்வு, ஆர்வமின்மை, தூக்கமின்மை, பதற்றம், கவலை, மது போதை, மன அழுத்தம்",
            "bn": "মন খারাপ, কিছুতে মন না লাগা, ঘুম না আসা, দুশ্চিন্তা, আতঙ্ক, নেশা, মানসিক চাপ",
            "te": "దిగులు, ఆసక్తి లేకపోవడం, నిద్రలేమి, ఆందోళన, భయం, మద్యం వ్యసనం, ఒత్తిడి",
            "hinglish": "udaas rehna, mann nahi lagta, neend nahi aati, ghabrahat, tension, nasha",
        },
    },
    {
        "id": "opd_dental",
        "names": {
            "en": "Dental", "hi": "दंत रोग", "mr": "दंतरोग", "ta": "பல் மருத்துவம்", "bn": "দন্ত বিভাগ",
            "te": "దంత విభాగం", "gu": "દાંત વિભાગ", "kn": "ದಂತ ವಿಭಾಗ", "ml": "ദന്തരോഗ വിഭാഗം",
        },
        "symptoms_en": "toothache, cavity, bleeding gums, swollen gums, bad breath, sensitivity to cold, loose teeth, mouth ulcer",
        "descriptors": {
            "hi": "दांत दर्द, दांत में कीड़ा, मसूड़ों से खून, मुंह से बदबू, ठंडा लगना",
            "mr": "दातदुखी, दाताला कीड, हिरड्यांतून रक्त, तोंडाला दुर्गंधी",
            "ta": "பல் வலி, பல் சொத்தை, ஈறுகளில் இரத்தம், வாய் துர்நாற்றம், கூச்சம்",
            "bn": "দাঁতে ব্যথা, দাঁতে পোকা, মাড়ি থেকে রক্ত, মুখে দুর্গন্ধ",
            "te": "పంటి నొప్పి, పిప్పి పన్ను, చిగుళ్ల నుండి రక్తం, నోటి దుర్వాసన",
            "hinglish": "daant dard, daant mein keeda, masudon se khoon, munh se badbu",
        },
    },
    {
        "id": "opd_oncology",
        "names": {
            "en": "Oncology (Cancer)", "hi": "कैंसर रोग (ऑन्कोलॉजी)", "mr": "कर्करोग (ऑन्कोलॉजी)", "ta": "புற்றுநோயியல்",
            "bn": "ক্যান্সার বিভাগ", "te": "క్యాన్సర్ విభాగం", "gu": "કેન્સર વિભાગ", "kn": "ಕ್ಯಾನ್ಸರ್ ವಿಭಾಗ", "ml": "അർബുദ ചികിത്സാ വിഭാഗം",
        },
        "symptoms_en": "lump in breast, non-healing mouth ulcer, white or red patch in mouth, unexplained weight loss, lump in neck, abnormal bleeding, cancer screening",
        "descriptors": {
            "hi": "स्तन में गांठ, मुंह का न भरने वाला छाला, गले में गांठ, बिना कारण वज़न घटना",
            "mr": "स्तनात गाठ, तोंडातील न बरी होणारी जखम, गळ्यात गाठ, कारणाशिवाय वजन कमी",
            "ta": "மார்பகத்தில் கட்டி, ஆறாத வாய்ப்புண், கழுத்தில் கட்டி, காரணமில்லாத எடை இழப்பு",
            "bn": "স্তনে চাকা, মুখে না সারা ঘা, গলায় গাঁট, অকারণে ওজন কমা",
            "te": "రొమ్ములో గడ్డ, మానని నోటి పుండు, మెడలో గడ్డ, కారణం లేకుండా బరువు తగ్గడం",
            "hinglish": "breast mein ganth, munh ka chhala theek nahi ho raha, gale mein ganth, wazan kam ho raha",
        },
    },
    {
        "id": "opd_physiotherapy",
        "names": {
            "en": "Physiotherapy", "hi": "फिजियोथेरेपी", "mr": "फिजिओथेरपी", "ta": "இயன்முறை மருத்துவம் (பிசியோதெரபி)",
            "bn": "ফিজিওথেরাপি", "te": "ఫిజియోథెరపీ", "gu": "ફિઝિયોથેરાપી", "kn": "ಫಿಸಿಯೋಥೆರಪಿ", "ml": "ഫിസിയോതെറാപ്പി",
        },
        "symptoms_en": "stiff shoulder, difficulty moving a joint, rehabilitation after stroke or fracture, muscle weakness, posture problems, exercises after injury",
        "descriptors": {
            "hi": "कंधा जाम होना, जोड़ हिलाने में दिक्कत, लकवे के बाद व्यायाम, मांसपेशियों में कमज़ोरी",
            "mr": "खांदा आखडणे, सांधा हलवण्यास त्रास, पक्षाघातानंतर व्यायाम, स्नायू कमजोरी",
            "ta": "தோள்பட்டை இறுக்கம், மூட்டை அசைக்க சிரமம், பக்கவாதத்திற்குப் பின் பயிற்சி, தசை பலவீனம்",
            "bn": "কাঁধ জমে যাওয়া, গাঁট নাড়াতে কষ্ট, স্ট্রোকের পর ব্যায়াম, পেশির দুর্বলতা",
            "te": "భుజం బిగుసుకుపోవడం, కీలు కదపడంలో ఇబ్బంది, పక్షవాతం తర్వాత వ్యాయామం, కండరాల బలహీనత",
            "hinglish": "kandha jam gaya, haath upar nahi uthta, lakwa ke baad exercise, kamzori",
        },
    },
    {
        "id": "opd_general_medicine",
        "names": {
            "en": "General Medicine", "hi": "सामान्य चिकित्सा (जनरल मेडिसिन)", "mr": "सामान्य औषधोपचार (जनरल मेडिसिन)",
            "ta": "பொது மருத்துவம்", "bn": "সাধারণ চিকিৎসা (মেডিসিন)", "te": "జనరల్ మెడిసిన్",
            "gu": "જનરલ મેડિસિન", "kn": "ಸಾಮಾನ್ಯ ವೈದ್ಯಕೀಯ", "ml": "ജനറൽ മെഡിസിൻ",
        },
        "symptoms_en": "fever, body ache, weakness, tiredness, fever with chills, cold and cough in adults, general check-up, unclear symptoms, anaemia",
        "descriptors": {
            "hi": "बुखार, बदन दर्द, कमज़ोरी, थकान, ठंड लगकर बुखार, सामान्य जांच",
            "mr": "ताप, अंगदुखी, अशक्तपणा, थकवा, थंडी वाजून ताप",
            "ta": "காய்ச்சல், உடல் வலி, சோர்வு, களைப்பு, குளிர் காய்ச்சல்",
            "bn": "জ্বর, গা ব্যথা, দুর্বলতা, ক্লান্তি, কাঁপুনি দিয়ে জ্বর",
            "te": "జ్వరం, ఒళ్ళు నొప్పులు, నీరసం, అలసట, చలి జ్వరం",
            "hinglish": "bukhar, badan dard, kamzori, thakaan, thand lagke bukhar",
        },
    },
]

GENERAL_MEDICINE_OPD = "opd_general_medicine"


# ---------------------------------------------------------------------------
# Colloquial phrases people actually type (romanised Hinglish / Marathi /
# Bengali etc.). Used two ways, both deterministic at query time:
#   1. embedded as an extra "colloquial" chunk of each OPD document;
#   2. as an exact-phrase keyword rule that adds OPD_KEYWORD_BOOST to that OPD.
# Added in v5 after "2 din se loose motion ho rahe hain" was routed to
# Pulmonology. Draft, pending clinician + native-speaker review.
# ---------------------------------------------------------------------------
OPD_COLLOQUIAL = {
    "opd_gastroenterology": ["loose motion", "loose motions", "dast", "dasta", "julab", "jhada", "patla paikhana",
                             "pet kharab", "pet me marod", "pet mein marod", "pet dard", "pet me dard", "pet mein dard",
                             "gas ban", "acidity", "khatte dakar", "ulti", "ultiyan", "vomiting", "kabz", "kabj",
                             "potty me khoon", "latrine me khoon", "food poisoning", "pet phool", "badhazmi"],
    "opd_cardiology": ["bp high", "high bp", "bp badh", "dil ki dhadkan", "dhadkan tez", "seene me bhaari",
                       "chhati me dard", "heart problem"],
    "opd_ophthalmology": ["aankh", "ankh", "aankhon", "dhundhla", "chashma", "motiyabind", "dolya", "chokh"],
    "opd_orthopedics": ["ghutna", "ghutne", "ghutno", "haddi", "kamar dard", "jodo me dard", "jodon mein dard",
                        "moch", "fracture", "gudghe"],
    "opd_dermatology": ["khujli", "kharish", "daad", "daag", "chamdi", "skin pe", "dane", "phunsi", "chakatte"],
    "opd_pulmonology": ["khansi", "khasi", "balgam", "saans phool", "saans lene me", "dama", "tb", "kafa"],
    "opd_neurology": ["sir dard", "sar dard", "chakkar", "mirgi", "daura", "jhunjhuni", "sunn pad", "migraine"],
    "opd_ent": ["kaan", "kan me", "naak", "gala kharab", "gale me dard", "tonsil", "awaaz baith", "sunai kam"],
    "opd_pediatrics": ["baby", "bachcha", "bachche", "bacche", "bachi", "shishu", "navjat", "mul", "bachha"],
    "opd_obgyn": ["period", "periods", "mahina", "masik", "safed pani", "garbh", "pregnant", "pregnancy",
                  "bachchedani"],
    "opd_nephrology": ["kidney", "gurde", "sujan pairon", "pairon me sujan", "dialysis", "creatinine"],
    "opd_urology": ["peshab", "pishab", "urine me jalan", "pathri", "stone", "baar baar peshab", "mutra"],
    "opd_endocrinology": ["sugar", "sugr", "diabetes", "madhumeh", "thyroid", "thairoid"],
    "opd_psychiatry": ["tension", "udaas", "neend nahi", "ghabrahat", "dar lagta", "depression", "akelapan"],
    "opd_dental": ["daant", "daat", "dant", "masude", "masudo", "keeda", "daadh"],
    "opd_oncology": ["gaanth", "gath", "ganth", "cancer", "chaala theek nahi", "chhale theek nahi"],
    "opd_physiotherapy": ["gardan akad", "gardan me dard", "kandha jam", "kandhe me dard", "akdan", "sciatica"],
    "opd_general_medicine": ["bukhar", "bukhaar", "taap", "jwar", "sardi", "zukam", "jukam", "kamzori",
                             "thakan", "badan dard", "body pain", "fever"],
}
OPD_KEYWORD_BOOST = 0.03   # added to an OPD's score when one of its phrases appears verbatim

# ---------------------------------------------------------------------------
# 3. CLINICAL CONDITIONS — 40 condition cards (Module 1, Step 2)
# ---------------------------------------------------------------------------

_PMJAY_NOTE = (
    "PM-JAY covers hospitalisation (secondary/tertiary care, up to Rs 5 lakh per family per year) at empanelled "
    "public and private hospitals. Routine OPD consultation is not a PM-JAY benefit but is free or low-cost at "
    "government hospital OPDs. Check eligibility at the hospital's Ayushman Mitra desk or call 14555."
)


def _cond(cid, opd_id, name_en, name_hi, symptoms_en, symptoms_hi, dos, donts, warning, pmjay_covered,
          pmjay_scope, jan_aushadhi, programme=""):
    return {
        "id": cid,
        "opd_id": opd_id,
        "name_en": name_en,
        "name_hi": name_hi,
        "symptoms_en": symptoms_en,
        "symptoms_hi": symptoms_hi,
        "self_care_dos": dos,
        "self_care_donts": donts,
        "red_flag_warning": warning,
        "pmjay": {"covered": pmjay_covered, "scope": pmjay_scope, "note": _PMJAY_NOTE},
        "jan_aushadhi_category": jan_aushadhi,
        "programme": programme,
        "source_alignment": "NHM / ICMR / MoHFW public guidance (paraphrased)",
        "verification_status": DRAFT,
    }


CLINICAL_CONDITIONS = [
    _cond("cond_hypertension", "opd_cardiology", "High blood pressure (Hypertension)", "उच्च रक्तचाप (हाई बीपी)",
          "headache, heaviness in head, neck pain, dizziness, often no symptoms, BP above 140/90",
          "सिर भारी लगना, गर्दन में दर्द, चक्कर, अक्सर कोई लक्षण नहीं",
          ["Check BP regularly at the nearest Ayushman Arogya Mandir / NCD clinic", "Reduce salt, walk 30 minutes daily",
           "Take prescribed BP tablets every day"],
          ["Do not stop BP medicines on your own when you feel fine", "Avoid tobacco and alcohol"],
          "Severe headache with blurred vision, chest pain or weakness on one side needs Emergency care.",
          False, "OPD management only; hospitalisation for hypertensive emergency or complications is covered.",
          "Antihypertensives (cardiovascular)", "NP-NCD (National Programme for Prevention & Control of NCDs)"),
    _cond("cond_angina", "opd_cardiology", "Angina / Coronary artery disease", "एनजाइना (हृदय की नसों में रुकावट)",
          "chest pain or tightness on walking or climbing stairs that settles with rest, breathlessness on exertion",
          "चलने या सीढ़ी चढ़ने पर सीने में दर्द जो आराम करने पर ठीक हो जाए",
          ["Get an ECG and cardiology review soon", "Rest when pain starts", "Control BP, sugar and cholesterol"],
          ["Do not ignore chest pain that is increasing", "Do not smoke"],
          "Chest pain at rest, lasting over 15 minutes or with sweating: call 108 immediately.",
          True, "Cardiology hospitalisation and procedures (e.g. angiography / angioplasty) at empanelled hospitals.",
          "Cardiovascular (antianginals, antiplatelets, statins)", "NP-NCD"),
    _cond("cond_gerd", "opd_gastroenterology", "Acidity / Gastritis / GERD", "एसिडिटी / गैस्ट्राइटिस",
          "burning in chest or upper stomach after meals, sour belching, bloating, nausea",
          "खाने के बाद सीने या पेट में जलन, खट्टी डकार, पेट फूलना",
          ["Eat small, regular meals", "Keep 2–3 hours between dinner and sleep", "Raise the head end of the bed"],
          ["Avoid painkillers without prescription", "Limit spicy, oily food, tea/coffee, alcohol and tobacco"],
          "Vomiting blood, black stools, weight loss or difficulty swallowing need urgent review.",
          False, "OPD management only; hospitalisation for GI bleeding or complications is covered.",
          "Gastrointestinal (antacids, acid reducers)"),
    _cond("cond_jaundice_hepatitis", "opd_gastroenterology", "Jaundice / Viral hepatitis", "पीलिया / हेपेटाइटिस",
          "yellow eyes and urine, loss of appetite, nausea, tiredness, pain in right upper abdomen",
          "आँखें और पेशाब पीले, भूख न लगना, जी मिचलाना, थकान",
          ["Drink safe boiled water, rest well", "Get liver function and hepatitis tests done",
           "Eat light home-cooked food"],
          ["Do not take herbal or unknown medicines for jaundice", "Avoid alcohol completely"],
          "Confusion, excessive sleepiness, bleeding or very dark urine with reduced output need Emergency care.",
          True, "Hospitalisation for acute hepatitis and liver complications.",
          "Gastrointestinal / hepatic support", "National Viral Hepatitis Control Programme"),
    _cond("cond_cataract", "opd_ophthalmology", "Cataract", "मोतियाबिंद",
          "slowly increasing blurred or cloudy vision in older adults, glare at night, faded colours",
          "बढ़ती उम्र में धीरे-धीरे धुंधला दिखना, रात में चकाचौंध",
          ["Get an eye check at the government hospital eye OPD", "Free cataract surgery is available in many government hospitals"],
          ["Do not use unprescribed eye drops", "Do not delay if vision affects daily work"],
          "Sudden painful loss of vision or red painful eye needs same-day eye Emergency.",
          True, "Cataract surgery with lens implant is a common PM-JAY ophthalmology package.",
          "Ophthalmic preparations", "National Programme for Control of Blindness & Visual Impairment"),
    _cond("cond_conjunctivitis", "opd_ophthalmology", "Conjunctivitis (Eye flu)", "आँख आना (कंजंक्टिवाइटिस)",
          "red eyes, watering, sticky discharge, itching, eyelids stuck in the morning",
          "आँखें लाल, पानी आना, चिपचिपा कीचड़, खुजली",
          ["Wash hands often, use a separate towel", "Clean eyes gently with clean water"],
          ["Do not use steroid eye drops without a doctor", "Do not rub the eyes"],
          "Severe eye pain, reduced vision or light sensitivity needs an eye specialist the same day.",
          False, "OPD condition; not a hospitalisation package.", "Ophthalmic preparations"),
    _cond("cond_knee_osteoarthritis", "opd_orthopedics", "Knee osteoarthritis", "घुटनों का गठिया (ऑस्टियोआर्थराइटिस)",
          "knee pain on walking and climbing stairs, morning stiffness, creaking, swelling in people over 45",
          "चलने और सीढ़ी चढ़ने पर घुटने में दर्द, सुबह जकड़न",
          ["Do regular knee-strengthening exercises", "Keep weight in a healthy range", "Use a walking stick if needed"],
          ["Avoid long-term painkillers without advice", "Avoid squatting and sitting cross-legged for long"],
          "Hot, very swollen knee with fever needs urgent review.",
          True, "Total knee replacement and orthopaedic surgical packages for advanced disease.",
          "Analgesics / musculoskeletal"),
    _cond("cond_low_back_pain", "opd_orthopedics", "Low back pain", "कमर दर्द",
          "lower back pain after lifting weight or long sitting, stiffness, pain may go to the leg",
          "वज़न उठाने या ज़्यादा देर बैठने के बाद कमर दर्द, पैर तक दर्द",
          ["Stay gently active, avoid bed rest for many days", "Use correct posture while lifting"],
          ["Do not lift heavy weights", "Avoid unprescribed painkiller injections"],
          "Back pain with loss of bladder/bowel control or leg weakness needs Emergency care.",
          False, "OPD management; spine surgery packages only for specific indications.", "Analgesics / musculoskeletal"),
    _cond("cond_ringworm", "opd_dermatology", "Ringworm (Tinea fungal infection)", "दाद (फंगल इन्फेक्शन)",
          "round red itchy patches with clear centre in groin, waist, thighs or body",
          "जांघ, कमर या शरीर पर गोल लाल खुजली वाले चकत्ते",
          ["Keep skin dry, wear loose cotton clothes", "Complete the full course of prescribed antifungal"],
          ["Do not apply steroid creams (mixed creams) from the market", "Do not share towels or clothes"],
          "Widespread infection or infection in diabetics needs dermatology review.",
          False, "OPD condition; not a hospitalisation package.", "Dermatological (antifungals)"),
    _cond("cond_scabies", "opd_dermatology", "Scabies", "खुजली (स्केबीज़)",
          "intense itching worse at night, small bumps between fingers, wrists, waist; family members also itching",
          "रात में ज़्यादा खुजली, उंगलियों के बीच दाने, परिवार में सभी को खुजली",
          ["Treat all family members at the same time", "Wash clothes and bedding in hot water"],
          ["Do not stop treatment early", "Do not scratch, it can cause infection"],
          "Pus-filled sores with fever need early review.",
          False, "OPD condition; not a hospitalisation package.", "Dermatological (scabicides)"),
    _cond("cond_tuberculosis", "opd_pulmonology", "Tuberculosis (TB)", "टीबी (क्षय रोग)",
          "cough for more than 2 weeks, blood in sputum, evening fever, night sweats, weight loss",
          "दो हफ्ते से ज़्यादा खांसी, बलगम में खून, शाम को बुखार, रात को पसीना, वज़न घटना",
          ["Get free sputum test (NAAT) at a government centre", "Treatment under NTEP is free; complete the full course",
           "Cover mouth while coughing"],
          ["Do not stop TB medicines midway", "Do not spit in the open"],
          "Coughing large amounts of blood or severe breathlessness needs Emergency care.",
          True, "Hospitalisation for TB complications; TB diagnosis and drugs are free under NTEP.",
          "Anti-tubercular (supplied free via NTEP)", "National TB Elimination Programme (NTEP), Ni-kshay Poshan Yojana"),
    _cond("cond_asthma", "opd_pulmonology", "Asthma", "दमा (अस्थमा)",
          "wheezing, breathlessness, chest tightness, night cough, worse with dust, smoke or cold air",
          "सांस में सीटी, सांस फूलना, रात को खांसी, धूल-धुएं से बढ़ना",
          ["Use inhaler exactly as taught", "Avoid dust, smoke and chulha smoke"],
          ["Do not stop controller inhaler when well", "Avoid smoking"],
          "Unable to speak, blue lips or no relief with inhaler: Emergency.",
          True, "Hospitalisation for acute severe asthma.", "Respiratory (bronchodilators, inhaled steroids)"),
    _cond("cond_migraine", "opd_neurology", "Migraine", "माइग्रेन",
          "throbbing one-sided headache with nausea or vomiting, sensitivity to light and sound",
          "एक तरफ धड़कता सिरदर्द, जी मिचलाना, रोशनी और आवाज़ से परेशानी",
          ["Rest in a dark quiet room", "Keep a regular sleep and meal routine", "Note triggers in a diary"],
          ["Avoid overusing painkillers (more than 10 days a month)", "Avoid skipping meals"],
          "Sudden worst-ever headache, headache with fever and stiff neck, or with weakness: Emergency.",
          False, "OPD condition.", "Analgesics / neurological"),
    _cond("cond_epilepsy", "opd_neurology", "Epilepsy (Fits)", "मिर्गी (दौरे)",
          "repeated fits, jerking of limbs, frothing from mouth, brief loss of awareness",
          "बार-बार दौरे, हाथ-पैर झटकना, मुंह से झाग",
          ["Take anti-epileptic medicines daily without missing", "Sleep adequately"],
          ["Do not stop medicines suddenly", "Avoid driving, swimming or working at heights until controlled"],
          "A fit lasting over 5 minutes or repeated fits without waking: call 108.",
          True, "Hospitalisation for status epilepticus and neurological admissions.", "Anti-epileptics"),
    _cond("cond_ear_infection", "opd_ent", "Ear infection (Otitis media)", "कान का संक्रमण",
          "ear pain, ear discharge, reduced hearing, fever, often after cold",
          "कान दर्द, कान बहना, कम सुनाई देना",
          ["Keep the ear dry", "See ENT if discharge continues"],
          ["Do not put oil or any liquid in the ear", "Do not clean with sticks or pins"],
          "Swelling behind the ear, severe headache or facial weakness needs urgent care.",
          True, "ENT surgical packages (e.g. tympanoplasty/mastoidectomy) for chronic ear disease.",
          "Antibiotics / ENT preparations"),
    _cond("cond_tonsillitis", "opd_ent", "Tonsillitis / Sore throat", "टॉन्सिल / गले में संक्रमण",
          "sore throat, pain on swallowing, fever, swollen tonsils",
          "गले में दर्द, निगलने में दर्द, बुखार, टॉन्सिल सूजना",
          ["Warm salt-water gargles", "Drink plenty of warm fluids"],
          ["Do not take antibiotics without prescription", "Avoid very cold and spicy food"],
          "Unable to open mouth, drooling or breathing trouble: Emergency.",
          True, "Tonsillectomy for recurrent tonsillitis.", "Antibiotics / analgesics"),
    _cond("cond_child_diarrhoea", "opd_pediatrics", "Diarrhoea in children", "बच्चों में दस्त",
          "child with loose watery stools, vomiting, thirst, reduced urine",
          "बच्चे को पानी जैसे दस्त, उल्टी, प्यास",
          ["Give ORS after every loose stool and zinc for 14 days", "Continue breastfeeding and normal food"],
          ["Do not stop feeding", "Do not give anti-diarrhoea medicines without doctor advice"],
          "Sunken eyes, not drinking, very sleepy, blood in stool: go to hospital immediately.",
          True, "Hospitalisation for diarrhoea with dehydration in children.", "ORS and zinc (also free at health centres)",
          "Intensified Diarrhoea Control Fortnight / STOP Diarrhoea Campaign"),
    _cond("cond_child_ari", "opd_pediatrics", "Cough and cold / chest infection in children", "बच्चों में खांसी-ज़ुकाम",
          "child with cough, runny nose, mild fever",
          "बच्चे को खांसी, नाक बहना, हल्का बुखार",
          ["Keep feeding and give extra fluids", "Clean the nose with saline drops"],
          ["Do not give cough syrups to young children without advice", "Avoid smoke around the child"],
          "Fast breathing, chest indrawing or unable to feed: hospital immediately (possible pneumonia).",
          True, "Hospitalisation for pneumonia in children.", "Paediatric preparations"),
    _cond("cond_pcos", "opd_obgyn", "PCOS (Polycystic ovary syndrome)", "पीसीओएस",
          "irregular or missed periods, weight gain, acne, excess facial hair",
          "अनियमित माहवारी, वज़न बढ़ना, मुंहासे, चेहरे पर बाल",
          ["Regular exercise and balanced diet", "Get hormone and ultrasound evaluation"],
          ["Do not take hormone pills without prescription"],
          "Very heavy bleeding with dizziness needs urgent care.",
          False, "OPD condition.", "Hormonal preparations"),
    _cond("cond_white_discharge", "opd_obgyn", "Vaginal discharge / Reproductive tract infection", "सफेद पानी (योनि संक्रमण)",
          "white or coloured vaginal discharge, itching, foul smell, lower abdominal pain",
          "सफेद पानी, खुजली, बदबू, पेट के निचले हिस्से में दर्द",
          ["Maintain hygiene with clean cotton underwear", "Partner may also need treatment"],
          ["Do not douche", "Do not self-treat repeatedly"],
          "Fever with severe lower abdominal pain needs urgent review.",
          False, "OPD condition; free RTI/STI services at government 'Suraksha' clinics.", "Anti-infectives",
          "National AIDS & STD Control Programme (Suraksha clinics)"),
    _cond("cond_ckd", "opd_nephrology", "Chronic kidney disease", "क्रोनिक किडनी रोग",
          "swelling of feet and face, reduced urine, tiredness, high creatinine, often in diabetes or high BP",
          "पैरों और चेहरे में सूजन, पेशाब कम, थकान, क्रिएटिनिन बढ़ा",
          ["Control sugar and BP strictly", "Follow a doctor-advised salt and fluid plan"],
          ["Avoid painkillers (NSAIDs) and unknown herbal medicines", "Do not self-start high protein supplements"],
          "Breathlessness, very low urine, drowsiness or high potassium need Emergency care.",
          True, "Hospitalisation and haemodialysis; free dialysis also under PM National Dialysis Programme.",
          "Renal / antihypertensives", "Pradhan Mantri National Dialysis Programme"),
    _cond("cond_nephrotic", "opd_nephrology", "Nephrotic syndrome (protein loss in urine)", "नेफ्रोटिक सिंड्रोम",
          "puffy face in the morning, swelling of body, frothy urine",
          "सुबह चेहरा फूला, शरीर में सूजन, झागदार पेशाब",
          ["Get urine protein test", "Limit salt"],
          ["Do not stop steroids suddenly if prescribed"],
          "Fever, abdominal pain or breathlessness with swelling needs urgent care.",
          True, "Hospitalisation for nephrotic syndrome and its complications.", "Renal / immunosuppressants"),
    _cond("cond_kidney_stone", "opd_urology", "Kidney stone", "गुर्दे की पथरी",
          "sudden severe pain in the side of the back going to the groin, blood in urine, vomiting, burning urine",
          "कमर के एक तरफ तेज़ दर्द जो नीचे जाए, पेशाब में खून, उल्टी",
          ["Drink 2.5–3 litres of water daily", "Get an ultrasound"],
          ["Do not ignore fever with stone pain", "Limit very salty food"],
          "Stone pain with fever and chills, or no urine: Emergency.",
          True, "Stone removal procedures (e.g. URS / PCNL / lithotripsy) at empanelled hospitals.",
          "Urological / analgesics"),
    _cond("cond_bph", "opd_urology", "Enlarged prostate (BPH)", "प्रोस्टेट बढ़ना",
          "older man with weak urine stream, frequent urination at night, incomplete emptying",
          "बुज़ुर्ग पुरुषों में पेशाब की धार कमज़ोर, रात में बार-बार पेशाब",
          ["Reduce fluids 2 hours before bed", "Get a urology check-up"],
          ["Avoid holding urine for long"],
          "Unable to pass urine at all: go to Emergency for catheter.",
          True, "Prostate surgery (TURP) packages.", "Urological"),
    _cond("cond_type2_diabetes", "opd_endocrinology", "Type 2 diabetes", "टाइप 2 मधुमेह (शुगर)",
          "excessive thirst, frequent urination, weight loss, tiredness, slow healing wounds, high HbA1c",
          "ज़्यादा प्यास, बार-बार पेशाब, वज़न घटना, थकान, घाव देर से भरना",
          ["Check sugar regularly; free screening at Ayushman Arogya Mandir", "Walk daily, reduce sugar and refined flour",
           "Check feet daily"],
          ["Do not stop medicines or insulin on your own", "Avoid unverified 'sugar cure' products"],
          "Vomiting, drowsiness, very high or very low sugar with confusion: Emergency.",
          False, "OPD management; hospitalisation for diabetic complications (e.g. DKA, foot infection) is covered.",
          "Antidiabetics (oral, insulin)", "NP-NCD"),
    _cond("cond_hypothyroidism", "opd_endocrinology", "Hypothyroidism", "हाइपोथायराइडिज़्म (थायराइड कम)",
          "tiredness, weight gain, feeling cold, constipation, hair fall, dry skin, high TSH",
          "थकान, वज़न बढ़ना, ठंड ज़्यादा लगना, बाल झड़ना",
          ["Take thyroid tablet empty stomach every morning", "Recheck TSH as advised"],
          ["Do not change the dose on your own"],
          "Extreme drowsiness or swelling with slowed heart rate needs urgent care.",
          False, "OPD condition.", "Hormonal (thyroid)"),
    _cond("cond_depression", "opd_psychiatry", "Depression", "अवसाद (डिप्रेशन)",
          "persistent sadness, loss of interest, poor sleep, low energy, feeling worthless for more than 2 weeks",
          "लगातार उदासी, किसी चीज़ में मन न लगना, नींद न आना, थकान",
          ["Talk to someone you trust", "Tele-MANAS 14416 offers free counselling", "Keep a daily routine"],
          ["Do not use alcohol to cope", "Do not stop prescribed medicines suddenly"],
          "Any thoughts of suicide: call 14416 or 112 immediately.",
          True, "Psychiatric hospitalisation where required.", "Psychiatric medicines",
          "National Mental Health Programme, Tele-MANAS"),
    _cond("cond_anxiety", "opd_psychiatry", "Anxiety / Panic", "चिंता / घबराहट",
          "constant worry, restlessness, palpitations, trembling, sudden panic episodes",
          "लगातार चिंता, बेचैनी, दिल की धड़कन तेज़, हाथ कांपना",
          ["Slow breathing exercises", "Regular sleep and exercise", "Tele-MANAS 14416 for support"],
          ["Avoid excess tea/coffee and alcohol"],
          "First-time chest pain with palpitations should be checked in Emergency to rule out heart problems.",
          False, "OPD condition.", "Psychiatric medicines", "Tele-MANAS"),
    _cond("cond_dental_caries", "opd_dental", "Tooth decay (Dental caries)", "दांत में कीड़ा (कैविटी)",
          "toothache, sensitivity to cold or sweet, black spot or hole in tooth, pain at night",
          "दांत दर्द, ठंडा-मीठा लगना, दांत में काला छेद",
          ["Brush twice daily with fluoride toothpaste", "Get filling done early"],
          ["Do not place tobacco or clove oil repeatedly on the tooth", "Limit sweets and sugary drinks"],
          "Facial swelling with fever or difficulty swallowing: urgent care.",
          False, "OPD dental care.", "Dental preparations"),
    _cond("cond_gum_disease", "opd_dental", "Gum disease (Gingivitis / Periodontitis)", "मसूड़ों की बीमारी",
          "bleeding gums while brushing, swollen gums, bad breath, loose teeth",
          "ब्रश करते समय मसूड़ों से खून, सूजन, मुंह से बदबू",
          ["Brush gently twice daily and floss", "Get professional cleaning"],
          ["Avoid tobacco and gutkha"],
          "Spontaneous heavy gum bleeding may need blood tests.",
          False, "OPD dental care.", "Dental preparations"),
    _cond("cond_oral_cancer_warning", "opd_oncology", "Possible oral cancer warning signs", "मुंह के कैंसर के चेतावनी संकेत",
          "mouth ulcer not healing for over 2 weeks, white or red patch, difficulty opening mouth, in tobacco or gutkha users",
          "दो हफ्ते से ज़्यादा न भरने वाला छाला, सफेद या लाल धब्बा, तंबाकू/गुटखा सेवन",
          ["Get the lesion examined soon; free oral cancer screening at NCD clinics", "Stop tobacco; quitline 1800-11-2356"],
          ["Do not wait for the ulcer to heal on its own"],
          "Bleeding, rapid growth or neck lump: see a doctor urgently.",
          True, "Cancer diagnosis, surgery, chemotherapy and radiotherapy packages.", "Oncology", "NP-NCD cancer screening"),
    _cond("cond_breast_lump", "opd_oncology", "Breast lump", "स्तन में गांठ",
          "painless lump in breast, change in breast shape, nipple discharge or skin dimpling",
          "स्तन में दर्द रहित गांठ, आकार में बदलाव, निप्पल से स्राव",
          ["Get clinical breast examination soon", "Free screening at NCD clinics / Ayushman Arogya Mandir"],
          ["Do not ignore a painless lump"],
          "Rapidly growing lump or skin ulcer needs urgent oncology review.",
          True, "Cancer diagnosis and treatment packages.", "Oncology", "NP-NCD cancer screening"),
    _cond("cond_frozen_shoulder", "opd_physiotherapy", "Frozen shoulder", "कंधा जाम होना (फ्रोज़न शोल्डर)",
          "shoulder stiffness and pain, cannot lift arm above head, common in diabetes",
          "कंधे में जकड़न और दर्द, हाथ ऊपर नहीं उठता",
          ["Do daily stretching exercises taught by the physiotherapist", "Use warm compress before exercise"],
          ["Do not keep the arm completely still for long"],
          "Shoulder pain with chest pain or sweating can be heart-related: Emergency.",
          False, "OPD physiotherapy.", "Analgesics / musculoskeletal"),
    _cond("cond_dengue", "opd_general_medicine", "Dengue fever", "डेंगू बुखार",
          "sudden high fever, severe body ache, pain behind eyes, headache, rash, low platelets",
          "अचानक तेज़ बुखार, बदन में बहुत दर्द, आँखों के पीछे दर्द, दाने",
          ["Drink plenty of fluids, ORS, coconut water", "Use paracetamol for fever as advised", "Get platelet count checked"],
          ["Do not take ibuprofen, aspirin or painkiller injections", "Prevent mosquito breeding; use nets"],
          "Bleeding, abdominal pain, repeated vomiting or cold skin: hospital Emergency now.",
          True, "Hospitalisation for dengue (with or without warning signs).", "Antipyretics",
          "National Centre for Vector Borne Diseases Control (NCVBDC)"),
    _cond("cond_typhoid", "opd_general_medicine", "Typhoid (Enteric fever)", "टाइफाइड",
          "fever rising day by day for over a week, abdominal pain, headache, loss of appetite, constipation or diarrhoea",
          "रोज़ बढ़ता बुखार, पेट दर्द, सिरदर्द, भूख न लगना",
          ["Drink boiled water, eat freshly cooked food", "Complete prescribed antibiotics"],
          ["Do not self-medicate with antibiotics", "Avoid street food and cut fruits"],
          "Severe abdominal pain, blood in stool or confusion: Emergency.",
          True, "Hospitalisation for enteric fever.", "Antibiotics / antipyretics"),
    _cond("cond_anaemia", "opd_general_medicine", "Iron deficiency anaemia", "खून की कमी (एनीमिया)",
          "tiredness, weakness, pale skin and eyelids, breathlessness on walking, low haemoglobin",
          "थकान, कमज़ोरी, चेहरा पीला, चलने पर सांस फूलना",
          ["Take iron-folic acid tablets as advised (free under Anemia Mukt Bharat)", "Eat green leafy vegetables, jaggery, pulses",
           "Deworming as advised"],
          ["Do not take tea or coffee with meals or iron tablets"],
          "Breathlessness at rest, chest pain or fainting: urgent hospital care.",
          True, "Hospitalisation for severe anaemia (e.g. transfusion).", "Haematinics (iron, folic acid)",
          "Anemia Mukt Bharat"),
    # v5 additions: common adult complaints that had no card before
    _cond("cond_acute_gastroenteritis", "opd_gastroenterology", "Acute diarrhoea / Gastroenteritis (adults)",
          "दस्त / पेट का संक्रमण (वयस्क)",
          "loose motions, watery stools several times a day, vomiting, stomach cramps, food poisoning, weakness",
          "पतले दस्त, बार-बार शौच, उल्टी, पेट में मरोड़, फूड पॉइज़निंग, कमज़ोरी",
          ["Drink ORS after every loose stool", "Eat light food such as khichdi, curd-rice or banana",
           "Wash hands with soap before eating and after using the toilet"],
          ["Do not take anti-diarrhoea or antibiotic tablets without a doctor's advice",
           "Avoid outside food and uncovered water"],
          "Blood in stool, very little urine, fainting or diarrhoea for more than 3 days needs urgent care.",
          True, "Hospitalisation for diarrhoea with dehydration is covered at empanelled hospitals.",
          "ORS and oral rehydration (also free at health centres)"),
    _cond("cond_uti", "opd_urology", "Urinary tract infection (UTI)", "पेशाब का संक्रमण (यूटीआई)",
          "burning while passing urine, passing urine again and again, lower belly pain, cloudy or smelly urine",
          "पेशाब में जलन, बार-बार पेशाब आना, पेड़ू में दर्द, बदबूदार पेशाब",
          ["Drink plenty of water", "Complete the full course of medicine the doctor prescribes"],
          ["Do not hold urine for long", "Do not take leftover antibiotics"],
          "Fever with chills, back pain or vomiting with burning urine needs urgent review.",
          False, "OPD management only; hospitalisation for kidney infection is covered.",
          "Anti-infectives (on prescription)"),
    _cond("cond_viral_fever", "opd_general_medicine", "Viral fever / Common cold", "वायरल बुखार / सर्दी-ज़ुकाम",
          "fever for 1 to 3 days, runny nose, sneezing, sore throat, body ache, mild cough",
          "1-3 दिन का बुखार, नाक बहना, छींक, गले में खराश, बदन दर्द",
          ["Rest and drink plenty of fluids", "Paracetamol for fever as advised by a doctor or pharmacist"],
          ["Do not take antibiotics for a cold without a doctor's advice"],
          "Fever above 3 days, breathlessness, rash or bleeding needs a doctor (dengue/malaria testing).",
          False, "OPD management only.", "Analgesics / antipyretics"),
    _cond("cond_cervical_spondylosis", "opd_physiotherapy", "Neck pain / Cervical spondylosis",
          "गर्दन दर्द / सर्वाइकल",
          "neck pain and stiffness, pain going to the shoulder or arm, tingling in fingers, worse with long screen use",
          "गर्दन में दर्द और अकड़न, कंधे या हाथ तक दर्द, उंगलियों में झनझनाहट",
          ["Keep the screen at eye level and take breaks", "Do the neck exercises a physiotherapist teaches"],
          ["Avoid very high pillows", "Do not get the neck cracked by untrained people"],
          "Weakness of arm or leg, or loss of bladder control, needs urgent review.",
          False, "OPD management only.", "Analgesics (on prescription)"),
]

# ---------------------------------------------------------------------------
# 4. LAB TERMS — 36 common Indian lab / imaging findings (Module 2)
# ---------------------------------------------------------------------------
# ``explain`` holds a one-sentence plain-language explanation per language.
# ``urgency``: routine | soon | urgent. The referral OPD name is rendered from
# OPD_DEPARTMENTS[...]["names"][lang] so every language shows the right doctor.


def _lab(lid, term, synonyms, opd_id, urgency, explain):
    return {
        "id": lid,
        "term": term,
        "synonyms": synonyms,
        "opd_id": opd_id,
        "urgency": urgency,
        "explain": explain,
        "verification_status": DRAFT,
    }


LAB_TERMS = [
    _lab("lab_hba1c_high", "Elevated HbA1c", ["high HbA1c", "glycated haemoglobin raised", "glycosylated hemoglobin high"],
         "opd_endocrinology", "soon", {
             "en": "Your average blood sugar over the last 2–3 months is high, which points to diabetes or poorly controlled diabetes.",
             "hi": "पिछले 2–3 महीनों का आपका औसत ब्लड शुगर ज़्यादा है, जो मधुमेह या अनियंत्रित मधुमेह की ओर इशारा करता है।",
             "mr": "मागील 2–3 महिन्यांतील तुमची सरासरी रक्तशर्करा जास्त आहे, जे मधुमेह किंवा अनियंत्रित मधुमेह दर्शवते.",
             "ta": "கடந்த 2–3 மாதங்களில் உங்கள் சராசரி இரத்தச் சர்க்கரை அதிகமாக உள்ளது; இது நீரிழிவு அல்லது கட்டுப்பாடற்ற நீரிழிவைக் குறிக்கிறது.",
             "bn": "গত ২–৩ মাসে আপনার রক্তে শর্করার গড় মাত্রা বেশি, যা ডায়াবেটিস বা অনিয়ন্ত্রিত ডায়াবেটিসের ইঙ্গিত দেয়।",
             "te": "గత 2–3 నెలల్లో మీ సగటు రక్తంలో చక్కెర ఎక్కువగా ఉంది; ఇది మధుమేహం లేదా నియంత్రణలో లేని మధుమేహాన్ని సూచిస్తుంది.",
             "gu": "છેલ્લા 2–3 મહિનાની તમારી સરેરાશ બ્લડ શુગર વધારે છે, જે ડાયાબિટીસ અથવા અનિયંત્રિત ડાયાબિટીસ સૂચવે છે.",
             "kn": "ಕಳೆದ 2–3 ತಿಂಗಳ ನಿಮ್ಮ ಸರಾಸರಿ ರಕ್ತದ ಸಕ್ಕರೆ ಹೆಚ್ಚಾಗಿದೆ; ಇದು ಮಧುಮೇಹ ಅಥವಾ ನಿಯಂತ್ರಣದಲ್ಲಿಲ್ಲದ ಮಧುಮೇಹವನ್ನು ಸೂಚಿಸುತ್ತದೆ.",
             "ml": "കഴിഞ്ഞ 2–3 മാസത്തെ നിങ്ങളുടെ ശരാശരി രക്തത്തിലെ പഞ്ചസാര കൂടുതലാണ്; ഇത് പ്രമേഹമോ നിയന്ത്രണമില്ലാത്ത പ്രമേഹമോ സൂചിപ്പിക്കുന്നു.",
         }),
    _lab("lab_fbs_high", "High fasting blood sugar", ["FBS raised", "fasting glucose high", "hyperglycemia"],
         "opd_endocrinology", "soon", {
             "en": "Your blood sugar after overnight fasting is above normal, which can mean diabetes or pre-diabetes.",
             "hi": "रात भर खाली पेट रहने के बाद आपका ब्लड शुगर सामान्य से ज़्यादा है, जो मधुमेह या प्री-डायबिटीज़ हो सकता है।",
             "mr": "रात्रभर उपाशी राहिल्यानंतर तुमची रक्तशर्करा सामान्यपेक्षा जास्त आहे, याचा अर्थ मधुमेह किंवा पूर्व-मधुमेह असू शकतो.",
             "ta": "இரவு முழுவதும் சாப்பிடாமல் இருந்த பின் உங்கள் இரத்தச் சர்க்கரை இயல்பை விட அதிகம்; இது நீரிழிவு அல்லது முன்-நீரிழிவாக இருக்கலாம்.",
             "bn": "সারারাত খালি পেটে থাকার পর আপনার রক্তে শর্করা স্বাভাবিকের চেয়ে বেশি, যা ডায়াবেটিস বা প্রি-ডায়াবেটিস হতে পারে।",
             "te": "రాత్రంతా ఉపవాసం తర్వాత మీ రక్తంలో చక్కెర సాధారణం కంటే ఎక్కువగా ఉంది; ఇది మధుమేహం లేదా ప్రీ-డయాబెటిస్ కావచ్చు.",
             "gu": "આખી રાત ભૂખ્યા રહ્યા પછી તમારી બ્લડ શુગર સામાન્ય કરતાં વધારે છે, જે ડાયાબિટીસ અથવા પ્રી-ડાયાબિટીસ હોઈ શકે છે.",
             "kn": "ರಾತ್ರಿಯಿಡೀ ಉಪವಾಸದ ನಂತರ ನಿಮ್ಮ ರಕ್ತದ ಸಕ್ಕರೆ ಸಾಮಾನ್ಯಕ್ಕಿಂತ ಹೆಚ್ಚಾಗಿದೆ; ಇದು ಮಧುಮೇಹ ಅಥವಾ ಪೂರ್ವ-ಮಧುಮೇಹ ಆಗಿರಬಹುದು.",
             "ml": "രാത്രി മുഴുവൻ ഉപവസിച്ച ശേഷമുള്ള നിങ്ങളുടെ രക്തത്തിലെ പഞ്ചസാര സാധാരണയേക്കാൾ കൂടുതലാണ്; ഇത് പ്രമേഹമോ പ്രീ-ഡയബറ്റിസോ ആകാം.",
         }),
    _lab("lab_microcytic_anaemia", "Microcytic Hypochromic Anaemia", ["microcytic hypochromic anemia", "low MCV low MCH", "iron deficiency picture"],
         "opd_general_medicine", "soon", {
             "en": "Your red blood cells are smaller and paler than normal, most often because the body is short of iron.",
             "hi": "आपकी लाल रक्त कोशिकाएं सामान्य से छोटी और फीकी हैं, जिसका सबसे आम कारण शरीर में आयरन की कमी है।",
             "mr": "तुमच्या लाल रक्तपेशी सामान्यपेक्षा लहान व फिकट आहेत, याचे सर्वात सामान्य कारण शरीरात लोहाची कमतरता आहे.",
             "ta": "உங்கள் இரத்த சிவப்பணுக்கள் இயல்பை விட சிறியதாகவும் வெளிறியதாகவும் உள்ளன; பெரும்பாலும் இது இரும்புச்சத்து குறைபாட்டால் ஏற்படுகிறது.",
             "bn": "আপনার লোহিত রক্তকণিকা স্বাভাবিকের চেয়ে ছোট ও ফ্যাকাশে, সাধারণত শরীরে আয়রনের ঘাটতির কারণে এমন হয়।",
             "te": "మీ ఎర్ర రక్త కణాలు సాధారణం కంటే చిన్నవిగా, పాలిపోయినట్లుగా ఉన్నాయి; ఇది ఎక్కువగా శరీరంలో ఇనుము లోపం వల్ల వస్తుంది.",
             "gu": "તમારા લાલ રક્તકણો સામાન્ય કરતાં નાના અને ફિક્કા છે, જેનું સૌથી સામાન્ય કારણ શરીરમાં આયર્નની ઉણપ છે.",
             "kn": "ನಿಮ್ಮ ಕೆಂಪು ರಕ್ತ ಕಣಗಳು ಸಾಮಾನ್ಯಕ್ಕಿಂತ ಚಿಕ್ಕದಾಗಿ ಮತ್ತು ಮಸುಕಾಗಿವೆ; ಇದಕ್ಕೆ ಸಾಮಾನ್ಯ ಕಾರಣ ದೇಹದಲ್ಲಿ ಕಬ್ಬಿಣದ ಕೊರತೆ.",
             "ml": "നിങ്ങളുടെ ചുവന്ന രക്താണുക്കൾ സാധാരണയേക്കാൾ ചെറുതും വിളറിയതുമാണ്; മിക്കപ്പോഴും ശരീരത്തിൽ ഇരുമ്പിന്റെ കുറവാണ് കാരണം.",
         }),
    _lab("lab_low_hb", "Low Haemoglobin", ["low hemoglobin", "Hb low", "anaemia", "anemia"],
         "opd_general_medicine", "soon", {
             "en": "Your blood has less haemoglobin than normal (anaemia), so less oxygen reaches the body, causing tiredness and breathlessness.",
             "hi": "आपके खून में हीमोग्लोबिन सामान्य से कम है (खून की कमी), इसलिए शरीर तक कम ऑक्सीजन पहुंचती है और थकान व सांस फूलती है।",
             "mr": "तुमच्या रक्तात हिमोग्लोबिन सामान्यपेक्षा कमी आहे (रक्तक्षय), त्यामुळे शरीराला कमी ऑक्सिजन मिळतो आणि थकवा व दम लागतो.",
             "ta": "உங்கள் இரத்தத்தில் ஹீமோகுளோபின் இயல்பை விட குறைவு (இரத்தசோகை); இதனால் உடலுக்கு குறைந்த ஆக்ஸிஜன் கிடைத்து சோர்வும் மூச்சுவாங்கலும் ஏற்படும்.",
             "bn": "আপনার রক্তে হিমোগ্লোবিন স্বাভাবিকের চেয়ে কম (রক্তাল্পতা), তাই শরীরে কম অক্সিজেন পৌঁছায় এবং ক্লান্তি ও শ্বাসকষ্ট হয়।",
             "te": "మీ రక్తంలో హిమోగ్లోబిన్ సాధారణం కంటే తక్కువగా ఉంది (రక్తహీనత); అందువల్ల శరీరానికి తక్కువ ఆక్సిజన్ అంది అలసట, ఆయాసం వస్తాయి.",
             "gu": "તમારા લોહીમાં હિમોગ્લોબિન સામાન્ય કરતાં ઓછું છે (એનિમિયા), તેથી શરીરને ઓછો ઓક્સિજન મળે છે અને થાક તથા શ્વાસ ચડે છે.",
             "kn": "ನಿಮ್ಮ ರಕ್ತದಲ್ಲಿ ಹಿಮೋಗ್ಲೋಬಿನ್ ಸಾಮಾನ್ಯಕ್ಕಿಂತ ಕಡಿಮೆ ಇದೆ (ರಕ್ತಹೀನತೆ); ಇದರಿಂದ ದೇಹಕ್ಕೆ ಕಡಿಮೆ ಆಮ್ಲಜನಕ ತಲುಪಿ ಆಯಾಸ ಮತ್ತು ಉಸಿರಾಟದ ತೊಂದರೆ ಆಗುತ್ತದೆ.",
             "ml": "നിങ്ങളുടെ രക്തത്തിൽ ഹീമോഗ്ലോബിൻ സാധാരണയേക്കാൾ കുറവാണ് (വിളർച്ച); അതിനാൽ ശരീരത്തിന് കുറച്ച് ഓക്സിജൻ മാത്രം ലഭിച്ച് ക്ഷീണവും ശ്വാസംമുട്ടലും ഉണ്ടാകുന്നു.",
         }),
    _lab("lab_creatinine_high", "Elevated Serum Creatinine", ["high creatinine", "raised S. creatinine", "azotemia"],
         "opd_nephrology", "soon", {
             "en": "Your kidneys are not filtering waste from the blood as well as they should; the cause and stage need a kidney check.",
             "hi": "आपकी किडनी खून से गंदगी उतनी अच्छी तरह साफ नहीं कर पा रही जितनी करनी चाहिए; कारण और स्तर जानने के लिए किडनी जांच ज़रूरी है।",
             "mr": "तुमची किडनी रक्तातील टाकाऊ पदार्थ योग्यरीत्या गाळत नाही; कारण व टप्पा जाणण्यासाठी किडनी तपासणी आवश्यक आहे.",
             "ta": "உங்கள் சிறுநீரகங்கள் இரத்தத்திலுள்ள கழிவுகளை சரியாக வடிகட்டவில்லை; காரணத்தையும் நிலையையும் அறிய சிறுநீரக பரிசோதனை தேவை.",
             "bn": "আপনার কিডনি রক্ত থেকে বর্জ্য ঠিকমতো ছাঁকতে পারছে না; কারণ ও পর্যায় জানতে কিডনি পরীক্ষা দরকার।",
             "te": "మీ కిడ్నీలు రక్తంలోని వ్యర్థాలను సరిగా వడపోయడం లేదు; కారణం, దశ తెలుసుకోవడానికి కిడ్నీ పరీక్ష అవసరం.",
             "gu": "તમારી કિડની લોહીમાંથી કચરો બરાબર ગાળી શકતી નથી; કારણ અને તબક્કો જાણવા કિડનીની તપાસ જરૂરી છે.",
             "kn": "ನಿಮ್ಮ ಮೂತ್ರಪಿಂಡಗಳು ರಕ್ತದಿಂದ ತ್ಯಾಜ್ಯವನ್ನು ಸರಿಯಾಗಿ ಶೋಧಿಸುತ್ತಿಲ್ಲ; ಕಾರಣ ಮತ್ತು ಹಂತ ತಿಳಿಯಲು ಮೂತ್ರಪಿಂಡ ಪರೀಕ್ಷೆ ಅಗತ್ಯ.",
             "ml": "നിങ്ങളുടെ വൃക്കകൾ രക്തത്തിലെ മാലിന്യങ്ങൾ ശരിയായി അരിച്ചുമാറ്റുന്നില്ല; കാരണവും ഘട്ടവും അറിയാൻ വൃക്ക പരിശോധന ആവശ്യമാണ്.",
         }),
    _lab("lab_urea_high", "High Blood Urea", ["raised BUN", "blood urea nitrogen high", "uremia"],
         "opd_nephrology", "soon", {
             "en": "A waste product called urea is building up in your blood, which can happen with kidney problems or dehydration.",
             "hi": "यूरिया नाम का अपशिष्ट पदार्थ आपके खून में बढ़ रहा है, जो किडनी की समस्या या पानी की कमी से हो सकता है।",
             "mr": "युरिया नावाचा टाकाऊ पदार्थ तुमच्या रक्तात वाढत आहे, हे किडनीच्या त्रासामुळे किंवा पाण्याच्या कमतरतेमुळे होऊ शकते.",
             "ta": "யூரியா எனும் கழிவுப் பொருள் உங்கள் இரத்தத்தில் அதிகரித்துள்ளது; இது சிறுநீரகப் பிரச்சனை அல்லது நீர்ச்சத்து குறைவால் ஏற்படலாம்.",
             "bn": "ইউরিয়া নামের বর্জ্য পদার্থ আপনার রক্তে বাড়ছে, যা কিডনির সমস্যা বা জলশূন্যতার কারণে হতে পারে।",
             "te": "యూరియా అనే వ్యర్థ పదార్థం మీ రక్తంలో పెరుగుతోంది; ఇది కిడ్నీ సమస్య లేదా డీహైడ్రేషన్ వల్ల కావచ్చు.",
             "gu": "યુરિયા નામનો કચરો તમારા લોહીમાં વધી રહ્યો છે, જે કિડનીની તકલીફ અથવા પાણીની ઉણપથી થઈ શકે છે.",
             "kn": "ಯೂರಿಯಾ ಎಂಬ ತ್ಯಾಜ್ಯ ವಸ್ತು ನಿಮ್ಮ ರಕ್ತದಲ್ಲಿ ಹೆಚ್ಚುತ್ತಿದೆ; ಇದು ಮೂತ್ರಪಿಂಡದ ಸಮಸ್ಯೆ ಅಥವಾ ನಿರ್ಜಲೀಕರಣದಿಂದ ಆಗಬಹುದು.",
             "ml": "യൂറിയ എന്ന മാലിന്യം നിങ്ങളുടെ രക്തത്തിൽ കൂടുന്നു; ഇത് വൃക്കരോഗം മൂലമോ നിർജ്ജലീകരണം മൂലമോ ആകാം.",
         }),
    _lab("lab_fatty_liver_g1", "Grade 1 Fatty Liver", ["mild hepatic steatosis", "fatty infiltration of liver grade I", "NAFLD"],
         "opd_gastroenterology", "routine", {
             "en": "A small amount of extra fat has collected in your liver; it is usually reversible with weight loss, exercise and avoiding alcohol.",
             "hi": "आपके लिवर में थोड़ी अतिरिक्त चर्बी जमा हो गई है; वज़न घटाने, व्यायाम और शराब छोड़ने से यह आमतौर पर ठीक हो सकती है।",
             "mr": "तुमच्या यकृतात थोडी जास्त चरबी साचली आहे; वजन कमी करणे, व्यायाम व दारू टाळल्याने ती सहसा कमी होऊ शकते.",
             "ta": "உங்கள் கல்லீரலில் சிறிதளவு கூடுதல் கொழுப்பு சேர்ந்துள்ளது; எடை குறைப்பு, உடற்பயிற்சி, மதுவைத் தவிர்த்தல் மூலம் இது பொதுவாக சரியாகும்.",
             "bn": "আপনার লিভারে সামান্য অতিরিক্ত চর্বি জমেছে; ওজন কমানো, ব্যায়াম ও মদ এড়ালে এটি সাধারণত সেরে যেতে পারে।",
             "te": "మీ కాలేయంలో కొద్దిగా అదనపు కొవ్వు చేరింది; బరువు తగ్గడం, వ్యాయామం, మద్యం మానడం ద్వారా ఇది సాధారణంగా తగ్గుతుంది.",
             "gu": "તમારા લીવરમાં થોડી વધારાની ચરબી જમા થઈ છે; વજન ઘટાડવા, કસરત અને દારૂ ટાળવાથી તે સામાન્ય રીતે મટી શકે છે.",
             "kn": "ನಿಮ್ಮ ಯಕೃತ್ತಿನಲ್ಲಿ ಸ್ವಲ್ಪ ಹೆಚ್ಚುವರಿ ಕೊಬ್ಬು ಸೇರಿದೆ; ತೂಕ ಇಳಿಕೆ, ವ್ಯಾಯಾಮ ಮತ್ತು ಮದ್ಯ ತ್ಯಜಿಸುವುದರಿಂದ ಇದು ಸಾಮಾನ್ಯವಾಗಿ ಸರಿಯಾಗುತ್ತದೆ.",
             "ml": "നിങ്ങളുടെ കരളിൽ അല്പം അധിക കൊഴുപ്പ് അടിഞ്ഞിട്ടുണ്ട്; ഭാരം കുറയ്ക്കൽ, വ്യായാമം, മദ്യം ഒഴിവാക്കൽ എന്നിവയിലൂടെ ഇത് സാധാരണയായി മാറും.",
         }),
    _lab("lab_sgpt_high", "Raised SGPT (ALT)", ["high ALT", "elevated liver enzymes", "SGOT SGPT raised", "transaminitis"],
         "opd_gastroenterology", "soon", {
             "en": "Liver enzymes are high, meaning your liver cells are irritated or injured, for example by fatty liver, hepatitis, alcohol or medicines.",
             "hi": "लिवर एंजाइम बढ़े हुए हैं, यानी लिवर की कोशिकाओं में सूजन या नुकसान है, जैसे फैटी लिवर, हेपेटाइटिस, शराब या दवाओं से।",
             "mr": "यकृताचे एन्झाइम वाढले आहेत, म्हणजे यकृत पेशींना सूज किंवा इजा आहे, उदा. फॅटी लिव्हर, हिपॅटायटिस, दारू किंवा औषधांमुळे.",
             "ta": "கல்லீரல் என்சைம்கள் அதிகமாக உள்ளன; கொழுப்பு கல்லீரல், ஹெபடைடிஸ், மது அல்லது மருந்துகளால் கல்லீரல் செல்கள் பாதிக்கப்பட்டுள்ளன என்று பொருள்.",
             "bn": "লিভারের এনজাইম বেড়েছে, অর্থাৎ ফ্যাটি লিভার, হেপাটাইটিস, মদ বা ওষুধের কারণে লিভারের কোষে প্রদাহ বা ক্ষতি হয়েছে।",
             "te": "కాలేయ ఎంజైమ్‌లు ఎక్కువగా ఉన్నాయి; అంటే ఫ్యాటీ లివర్, హెపటైటిస్, మద్యం లేదా మందుల వల్ల కాలేయ కణాలు దెబ్బతిన్నాయి.",
             "gu": "લીવરના એન્ઝાઇમ વધેલા છે, એટલે ફેટી લીવર, હેપેટાઇટિસ, દારૂ કે દવાઓને કારણે લીવરના કોષોમાં સોજો કે નુકસાન છે.",
             "kn": "ಯಕೃತ್ ಕಿಣ್ವಗಳು ಹೆಚ್ಚಾಗಿವೆ; ಅಂದರೆ ಕೊಬ್ಬಿನ ಯಕೃತ್, ಹೆಪಟೈಟಿಸ್, ಮದ್ಯ ಅಥವಾ ಔಷಧಿಗಳಿಂದ ಯಕೃತ್ ಕೋಶಗಳಿಗೆ ಹಾನಿಯಾಗಿದೆ.",
             "ml": "കരൾ എൻസൈമുകൾ കൂടുതലാണ്; ഫാറ്റി ലിവർ, ഹെപ്പറ്റൈറ്റിസ്, മദ്യം അല്ലെങ്കിൽ മരുന്നുകൾ മൂലം കരൾ കോശങ്ങൾക്ക് ക്ഷതമുണ്ടെന്നാണ് അർത്ഥം.",
         }),
    _lab("lab_bilirubin_high", "Raised Serum Bilirubin", ["hyperbilirubinemia", "high bilirubin", "jaundice"],
         "opd_gastroenterology", "soon", {
             "en": "A yellow pigment called bilirubin is high in your blood, which causes jaundice and usually points to a liver or bile-duct problem.",
             "hi": "खून में बिलीरुबिन नाम का पीला पदार्थ बढ़ा है, जिससे पीलिया होता है और यह आमतौर पर लिवर या पित्त नली की समस्या दर्शाता है।",
             "mr": "रक्तात बिलिरुबिन नावाचे पिवळे द्रव्य वाढले आहे, ज्यामुळे कावीळ होते व हे सहसा यकृत किंवा पित्तनलिकेचा त्रास दर्शवते.",
             "ta": "பிலிருபின் எனும் மஞ்சள் நிறமி இரத்தத்தில் அதிகமாக உள்ளது; இது மஞ்சள் காமாலையை ஏற்படுத்தும், பொதுவாக கல்லீரல் அல்லது பித்தநாளப் பிரச்சனையைக் குறிக்கும்.",
             "bn": "রক্তে বিলিরুবিন নামের হলুদ রঞ্জক বেড়েছে, যা জন্ডিস ঘটায় এবং সাধারণত লিভার বা পিত্তনালীর সমস্যা নির্দেশ করে।",
             "te": "బిలిరుబిన్ అనే పసుపు వర్ణకం రక్తంలో ఎక్కువగా ఉంది; ఇది కామెర్లకు కారణమవుతుంది, సాధారణంగా కాలేయం లేదా పిత్తనాళ సమస్యను సూచిస్తుంది.",
             "gu": "લોહીમાં બિલીરૂબિન નામનો પીળો પદાર્થ વધ્યો છે, જે કમળો કરે છે અને સામાન્ય રીતે લીવર કે પિત્તનળીની તકલીફ સૂચવે છે.",
             "kn": "ಬಿಲಿರುಬಿನ್ ಎಂಬ ಹಳದಿ ವರ್ಣದ್ರವ್ಯ ರಕ್ತದಲ್ಲಿ ಹೆಚ್ಚಾಗಿದೆ; ಇದು ಕಾಮಾಲೆ ಉಂಟುಮಾಡುತ್ತದೆ ಮತ್ತು ಸಾಮಾನ್ಯವಾಗಿ ಯಕೃತ್ ಅಥವಾ ಪಿತ್ತನಾಳದ ಸಮಸ್ಯೆಯನ್ನು ಸೂಚಿಸುತ್ತದೆ.",
             "ml": "ബിലിറൂബിൻ എന്ന മഞ്ഞ വർണ്ണവസ്തു രക്തത്തിൽ കൂടുതലാണ്; ഇത് മഞ്ഞപ്പിത്തത്തിന് കാരണമാകുന്നു, സാധാരണയായി കരൾ അല്ലെങ്കിൽ പിത്തനാളി പ്രശ്നം സൂചിപ്പിക്കുന്നു.",
         }),
    _lab("lab_thrombocytopenia", "Thrombocytopenia", ["low platelet count", "platelets low", "low platelets"],
         "opd_general_medicine", "urgent", {
             "en": "Your platelets, which help blood to clot, are low; in India this is often due to dengue or other infections and needs prompt review.",
             "hi": "खून का थक्का बनाने वाले प्लेटलेट्स कम हैं; भारत में इसका आम कारण डेंगू या अन्य संक्रमण है और तुरंत जांच ज़रूरी है।",
             "mr": "रक्त गोठण्यास मदत करणाऱ्या प्लेटलेट्स कमी आहेत; भारतात याचे सामान्य कारण डेंग्यू किंवा इतर संसर्ग आहे व लगेच तपासणी आवश्यक आहे.",
             "ta": "இரத்தம் உறைய உதவும் தட்டணுக்கள் குறைவாக உள்ளன; இந்தியாவில் இது பெரும்பாலும் டெங்கு அல்லது பிற தொற்றுகளால் ஏற்படும், உடனடி பரிசோதனை தேவை.",
             "bn": "রক্ত জমাট বাঁধতে সাহায্যকারী প্লেটলেট কমে গেছে; ভারতে এর সাধারণ কারণ ডেঙ্গি বা অন্য সংক্রমণ, দ্রুত পরীক্ষা দরকার।",
             "te": "రక్తం గడ్డకట్టడానికి సహాయపడే ప్లేట్‌లెట్లు తక్కువగా ఉన్నాయి; భారతదేశంలో ఇది తరచుగా డెంగ్యూ లేదా ఇతర ఇన్ఫెక్షన్ల వల్ల వస్తుంది, వెంటనే పరీక్ష అవసరం.",
             "gu": "લોહી ગંઠાવામાં મદદ કરતા પ્લેટલેટ્સ ઓછા છે; ભારતમાં તેનું સામાન્ય કારણ ડેન્ગ્યુ કે અન્ય ચેપ છે અને તરત તપાસ જરૂરી છે.",
             "kn": "ರಕ್ತ ಹೆಪ್ಪುಗಟ್ಟಲು ಸಹಾಯ ಮಾಡುವ ಪ್ಲೇಟ್‌ಲೆಟ್‌ಗಳು ಕಡಿಮೆಯಾಗಿವೆ; ಭಾರತದಲ್ಲಿ ಇದಕ್ಕೆ ಸಾಮಾನ್ಯವಾಗಿ ಡೆಂಗ್ಯೂ ಅಥವಾ ಇತರ ಸೋಂಕು ಕಾರಣ, ತಕ್ಷಣ ಪರೀಕ್ಷೆ ಅಗತ್ಯ.",
             "ml": "രക്തം കട്ടപിടിക്കാൻ സഹായിക്കുന്ന പ്ലേറ്റ്‌ലെറ്റുകൾ കുറവാണ്; ഇന്ത്യയിൽ ഇത് പലപ്പോഴും ഡെങ്കിയോ മറ്റ് അണുബാധകളോ മൂലമാണ്, ഉടൻ പരിശോധന ആവശ്യമാണ്.",
         }),
    _lab("lab_leukocytosis", "Leukocytosis", ["high WBC count", "raised TLC", "high white blood cells"],
         "opd_general_medicine", "soon", {
             "en": "Your white blood cell count is high, which usually means the body is fighting an infection or inflammation.",
             "hi": "आपकी सफेद रक्त कोशिकाओं की संख्या ज़्यादा है, जिसका आमतौर पर मतलब है कि शरीर किसी संक्रमण या सूजन से लड़ रहा है।",
             "mr": "तुमच्या पांढऱ्या रक्तपेशींची संख्या जास्त आहे, याचा अर्थ सहसा शरीर एखाद्या संसर्गाशी किंवा सुजेशी लढत आहे.",
             "ta": "உங்கள் வெள்ளை இரத்த அணுக்களின் எண்ணிக்கை அதிகம்; பொதுவாக உடல் ஒரு தொற்று அல்லது வீக்கத்துடன் போராடுகிறது என்று பொருள்.",
             "bn": "আপনার শ্বেত রক্তকণিকার সংখ্যা বেশি, যার সাধারণ অর্থ শরীর কোনো সংক্রমণ বা প্রদাহের সঙ্গে লড়ছে।",
             "te": "మీ తెల్ల రక్త కణాల సంఖ్య ఎక్కువగా ఉంది; సాధారణంగా శరీరం ఏదో ఇన్ఫెక్షన్ లేదా వాపుతో పోరాడుతోందని అర్థం.",
             "gu": "તમારા શ્વેતકણોની સંખ્યા વધારે છે, જેનો સામાન્ય અર્થ છે કે શરીર કોઈ ચેપ કે સોજા સામે લડી રહ્યું છે.",
             "kn": "ನಿಮ್ಮ ಬಿಳಿ ರಕ್ತ ಕಣಗಳ ಸಂಖ್ಯೆ ಹೆಚ್ಚಾಗಿದೆ; ಸಾಮಾನ್ಯವಾಗಿ ದೇಹವು ಸೋಂಕು ಅಥವಾ ಉರಿಯೂತದ ವಿರುದ್ಧ ಹೋರಾಡುತ್ತಿದೆ ಎಂದರ್ಥ.",
             "ml": "നിങ്ങളുടെ വെളുത്ത രക്താണുക്കളുടെ എണ്ണം കൂടുതലാണ്; സാധാരണയായി ശരീരം ഒരു അണുബാധയോടോ വീക്കത്തോടോ പോരാടുന്നു എന്നാണ് അർത്ഥം.",
         }),
    _lab("lab_leukopenia", "Leukopenia", ["low WBC count", "low TLC", "low white blood cells"],
         "opd_general_medicine", "soon", {
             "en": "Your white blood cell count is low, which can happen in viral fevers like dengue or with some medicines, and can lower immunity.",
             "hi": "आपकी सफेद रक्त कोशिकाएं कम हैं, जो डेंगू जैसे वायरल बुखार या कुछ दवाओं से हो सकता है और इससे रोग प्रतिरोधक क्षमता घट सकती है।",
             "mr": "तुमच्या पांढऱ्या रक्तपेशी कमी आहेत, हे डेंग्यूसारख्या विषाणूजन्य तापात किंवा काही औषधांमुळे होऊ शकते आणि प्रतिकारशक्ती कमी होऊ शकते.",
             "ta": "உங்கள் வெள்ளை இரத்த அணுக்கள் குறைவாக உள்ளன; டெங்கு போன்ற வைரஸ் காய்ச்சல் அல்லது சில மருந்துகளால் இது ஏற்படலாம், நோய் எதிர்ப்பு சக்தி குறையலாம்.",
             "bn": "আপনার শ্বেত রক্তকণিকা কম, যা ডেঙ্গির মতো ভাইরাল জ্বর বা কিছু ওষুধে হতে পারে এবং রোগপ্রতিরোধ ক্ষমতা কমাতে পারে।",
             "te": "మీ తెల్ల రక్త కణాలు తక్కువగా ఉన్నాయి; డెంగ్యూ వంటి వైరల్ జ్వరాలు లేదా కొన్ని మందుల వల్ల ఇది రావచ్చు, రోగనిరోధక శక్తి తగ్గవచ్చు.",
             "gu": "તમારા શ્વેતકણો ઓછા છે, જે ડેન્ગ્યુ જેવા વાયરલ તાવ કે કેટલીક દવાઓથી થઈ શકે છે અને રોગપ્રતિકારક શક્તિ ઘટાડી શકે છે.",
             "kn": "ನಿಮ್ಮ ಬಿಳಿ ರಕ್ತ ಕಣಗಳು ಕಡಿಮೆಯಾಗಿವೆ; ಡೆಂಗ್ಯೂನಂತಹ ವೈರಲ್ ಜ್ವರ ಅಥವಾ ಕೆಲವು ಔಷಧಿಗಳಿಂದ ಇದು ಆಗಬಹುದು ಮತ್ತು ರೋಗನಿರೋಧಕ ಶಕ್ತಿ ಕಡಿಮೆಯಾಗಬಹುದು.",
             "ml": "നിങ്ങളുടെ വെളുത്ത രക്താണുക്കൾ കുറവാണ്; ഡെങ്കി പോലുള്ള വൈറൽ പനിയിലോ ചില മരുന്നുകൾ മൂലമോ ഇത് സംഭവിക്കാം, പ്രതിരോധശേഷി കുറയാം.",
         }),
    _lab("lab_tsh_high", "Raised TSH", ["high TSH", "elevated thyroid stimulating hormone", "hypothyroid profile"],
         "opd_endocrinology", "routine", {
             "en": "A high TSH usually means your thyroid gland is underactive (hypothyroidism), which can cause tiredness and weight gain.",
             "hi": "टीएसएच ज़्यादा होने का आमतौर पर मतलब है कि थायराइड ग्रंथि कम काम कर रही है (हाइपोथायराइडिज़्म), जिससे थकान और वज़न बढ़ सकता है।",
             "mr": "टीएसएच जास्त असणे म्हणजे सहसा थायरॉईड ग्रंथी कमी काम करत आहे (हायपोथायरॉईडिझम), ज्यामुळे थकवा व वजन वाढ होऊ शकते.",
             "ta": "TSH அதிகமாக இருப்பது பொதுவாக தைராய்டு சுரப்பி குறைவாக செயல்படுவதைக் குறிக்கிறது (ஹைப்போதைராய்டிசம்); இதனால் சோர்வும் எடை அதிகரிப்பும் ஏற்படலாம்.",
             "bn": "TSH বেশি হওয়ার সাধারণ অর্থ থাইরয়েড গ্রন্থি কম কাজ করছে (হাইপোথাইরয়েডিজম), যাতে ক্লান্তি ও ওজন বাড়তে পারে।",
             "te": "TSH ఎక్కువగా ఉండటం సాధారణంగా థైరాయిడ్ గ్రంథి తక్కువగా పనిచేస్తోందని (హైపోథైరాయిడిజం) సూచిస్తుంది; దీనివల్ల అలసట, బరువు పెరగడం జరగవచ్చు.",
             "gu": "TSH વધારે હોવાનો સામાન્ય અર્થ છે કે થાઇરોઇડ ગ્રંથિ ઓછું કામ કરે છે (હાઇપોથાઇરોઇડિઝમ), જેનાથી થાક અને વજન વધી શકે છે.",
             "kn": "TSH ಹೆಚ್ಚಾಗಿರುವುದು ಸಾಮಾನ್ಯವಾಗಿ ಥೈರಾಯ್ಡ್ ಗ್ರಂಥಿ ಕಡಿಮೆ ಕೆಲಸ ಮಾಡುತ್ತಿದೆ (ಹೈಪೋಥೈರಾಯ್ಡಿಸಮ್) ಎಂದು ಸೂಚಿಸುತ್ತದೆ; ಇದರಿಂದ ಆಯಾಸ ಮತ್ತು ತೂಕ ಹೆಚ್ಚಳ ಆಗಬಹುದು.",
             "ml": "TSH കൂടുതലാകുന്നത് സാധാരണയായി തൈറോയ്ഡ് ഗ്രന്ഥി കുറച്ച് പ്രവർത്തിക്കുന്നു (ഹൈപ്പോതൈറോയ്ഡിസം) എന്നാണ്; ഇത് ക്ഷീണവും ഭാരവർധനയും ഉണ്ടാക്കാം.",
         }),
    _lab("lab_tsh_low", "Low TSH", ["suppressed TSH", "hyperthyroid profile", "TSH below range"],
         "opd_endocrinology", "soon", {
             "en": "A low TSH usually means your thyroid gland is overactive (hyperthyroidism), which can cause weight loss, palpitations and tremors.",
             "hi": "टीएसएच कम होने का आमतौर पर मतलब है कि थायराइड ग्रंथि ज़्यादा काम कर रही है (हाइपरथायराइडिज़्म), जिससे वज़न घटना, धड़कन तेज़ और हाथ कांपना हो सकता है।",
             "mr": "टीएसएच कमी असणे म्हणजे सहसा थायरॉईड ग्रंथी जास्त काम करत आहे (हायपरथायरॉईडिझम), ज्यामुळे वजन घटणे, धडधड व थरथर होऊ शकते.",
             "ta": "TSH குறைவாக இருப்பது பொதுவாக தைராய்டு அதிகமாக செயல்படுவதைக் குறிக்கிறது (ஹைப்பர்தைராய்டிசம்); இதனால் எடை குறைவு, படபடப்பு, நடுக்கம் ஏற்படலாம்.",
             "bn": "TSH কম হওয়ার সাধারণ অর্থ থাইরয়েড গ্রন্থি বেশি কাজ করছে (হাইপারথাইরয়েডিজম), যাতে ওজন কমা, বুক ধড়ফড় ও হাত কাঁপা হতে পারে।",
             "te": "TSH తక్కువగా ఉండటం సాధారణంగా థైరాయిడ్ ఎక్కువగా పనిచేస్తోందని (హైపర్‌థైరాయిడిజం) సూచిస్తుంది; బరువు తగ్గడం, గుండె దడ, వణుకు రావచ్చు.",
             "gu": "TSH ઓછું હોવાનો સામાન્ય અર્થ છે કે થાઇરોઇડ ગ્રંથિ વધુ કામ કરે છે (હાઇપરથાઇરોઇડિઝમ), જેનાથી વજન ઘટવું, ધબકારા વધવા અને ધ્રુજારી થઈ શકે છે.",
             "kn": "TSH ಕಡಿಮೆ ಇರುವುದು ಸಾಮಾನ್ಯವಾಗಿ ಥೈರಾಯ್ಡ್ ಹೆಚ್ಚು ಕೆಲಸ ಮಾಡುತ್ತಿದೆ (ಹೈಪರ್‌ಥೈರಾಯ್ಡಿಸಮ್) ಎಂದು ಸೂಚಿಸುತ್ತದೆ; ತೂಕ ಇಳಿಕೆ, ಎದೆ ಬಡಿತ ಮತ್ತು ನಡುಕ ಉಂಟಾಗಬಹುದು.",
             "ml": "TSH കുറവാകുന്നത് സാധാരണയായി തൈറോയ്ഡ് അമിതമായി പ്രവർത്തിക്കുന്നു (ഹൈപ്പർതൈറോയ്ഡിസം) എന്നാണ്; ഭാരക്കുറവ്, നെഞ്ചിടിപ്പ്, വിറയൽ എന്നിവ ഉണ്ടാകാം.",
         }),
    _lab("lab_ldl_high", "High LDL Cholesterol", ["raised LDL", "dyslipidemia", "high bad cholesterol"],
         "opd_cardiology", "routine", {
             "en": "Your 'bad' cholesterol is high, which can deposit in blood vessels and raise the risk of heart attack and stroke.",
             "hi": "आपका 'खराब' कोलेस्ट्रॉल ज़्यादा है, जो नसों में जमकर हार्ट अटैक और स्ट्रोक का खतरा बढ़ा सकता है।",
             "mr": "तुमचे 'वाईट' कोलेस्टेरॉल जास्त आहे, जे रक्तवाहिन्यांत साचून हृदयविकार व पक्षाघाताचा धोका वाढवू शकते.",
             "ta": "உங்கள் 'கெட்ட' கொலஸ்ட்ரால் அதிகமாக உள்ளது; இது இரத்தக் குழாய்களில் படிந்து மாரடைப்பு மற்றும் பக்கவாத அபாயத்தை அதிகரிக்கும்.",
             "bn": "আপনার 'খারাপ' কোলেস্টেরল বেশি, যা রক্তনালীতে জমে হার্ট অ্যাটাক ও স্ট্রোকের ঝুঁকি বাড়াতে পারে।",
             "te": "మీ 'చెడు' కొలెస్ట్రాల్ ఎక్కువగా ఉంది; ఇది రక్తనాళాల్లో పేరుకుని గుండెపోటు, పక్షవాతం ప్రమాదాన్ని పెంచుతుంది.",
             "gu": "તમારું 'ખરાબ' કોલેસ્ટ્રોલ વધારે છે, જે નસોમાં જમા થઈને હાર્ટ એટેક અને સ્ટ્રોકનું જોખમ વધારી શકે છે.",
             "kn": "ನಿಮ್ಮ 'ಕೆಟ್ಟ' ಕೊಲೆಸ್ಟ್ರಾಲ್ ಹೆಚ್ಚಾಗಿದೆ; ಇದು ರಕ್ತನಾಳಗಳಲ್ಲಿ ಶೇಖರಣೆಯಾಗಿ ಹೃದಯಾಘಾತ ಮತ್ತು ಪಾರ್ಶ್ವವಾಯು ಅಪಾಯ ಹೆಚ್ಚಿಸುತ್ತದೆ.",
             "ml": "നിങ്ങളുടെ 'ചീത്ത' കൊളസ്ട്രോൾ കൂടുതലാണ്; ഇത് രക്തക്കുഴലുകളിൽ അടിഞ്ഞ് ഹൃദയാഘാതത്തിന്റെയും പക്ഷാഘാതത്തിന്റെയും സാധ്യത കൂട്ടുന്നു.",
         }),
    _lab("lab_triglycerides_high", "High Triglycerides", ["hypertriglyceridemia", "raised TG", "high blood fats"],
         "opd_cardiology", "routine", {
             "en": "The fat level in your blood is high, often linked to sugar, refined carbohydrates, alcohol and low activity, and raises heart risk.",
             "hi": "खून में वसा (चर्बी) का स्तर ज़्यादा है, जो अक्सर मीठा, मैदा, शराब और कम शारीरिक गतिविधि से जुड़ा होता है और दिल का खतरा बढ़ाता है।",
             "mr": "रक्तातील चरबीचे प्रमाण जास्त आहे, जे सहसा साखर, मैदा, दारू व कमी हालचालींशी संबंधित असते आणि हृदयाचा धोका वाढवते.",
             "ta": "உங்கள் இரத்தத்தில் கொழுப்பு அளவு அதிகம்; இது பெரும்பாலும் சர்க்கரை, மைதா, மது மற்றும் குறைந்த உடல் இயக்கத்துடன் தொடர்புடையது, இதய அபாயத்தை அதிகரிக்கும்.",
             "bn": "রক্তে চর্বির মাত্রা বেশি, যা প্রায়ই চিনি, ময়দা, মদ ও কম শারীরিক পরিশ্রমের সঙ্গে যুক্ত এবং হৃদরোগের ঝুঁকি বাড়ায়।",
             "te": "మీ రక్తంలో కొవ్వు స్థాయి ఎక్కువగా ఉంది; ఇది తరచుగా చక్కెర, మైదా, మద్యం, తక్కువ శారీరక శ్రమతో ముడిపడి గుండె ప్రమాదాన్ని పెంచుతుంది.",
             "gu": "લોહીમાં ચરબીનું પ્રમાણ વધારે છે, જે ઘણીવાર ખાંડ, મેંદો, દારૂ અને ઓછી પ્રવૃત્તિ સાથે જોડાયેલું છે અને હૃદયનું જોખમ વધારે છે.",
             "kn": "ನಿಮ್ಮ ರಕ್ತದಲ್ಲಿ ಕೊಬ್ಬಿನ ಮಟ್ಟ ಹೆಚ್ಚಾಗಿದೆ; ಇದು ಹೆಚ್ಚಾಗಿ ಸಕ್ಕರೆ, ಮೈದಾ, ಮದ್ಯ ಮತ್ತು ಕಡಿಮೆ ಚಟುವಟಿಕೆಗೆ ಸಂಬಂಧಿಸಿದ್ದು ಹೃದಯದ ಅಪಾಯ ಹೆಚ್ಚಿಸುತ್ತದೆ.",
             "ml": "രക്തത്തിലെ കൊഴുപ്പിന്റെ അളവ് കൂടുതലാണ്; ഇത് പലപ്പോഴും പഞ്ചസാര, മൈദ, മദ്യം, കുറഞ്ഞ വ്യായാമം എന്നിവയുമായി ബന്ധപ്പെട്ടതും ഹൃദ്രോഗ സാധ്യത കൂട്ടുന്നതുമാണ്.",
         }),
    _lab("lab_uric_acid_high", "Hyperuricemia", ["high uric acid", "raised serum uric acid", "gout"],
         "opd_general_medicine", "routine", {
             "en": "Uric acid is high in your blood; it can form crystals in joints (gout) or kidney stones.",
             "hi": "आपके खून में यूरिक एसिड ज़्यादा है; यह जोड़ों में क्रिस्टल (गठिया/गाउट) या गुर्दे की पथरी बना सकता है।",
             "mr": "तुमच्या रक्तात युरिक ऍसिड जास्त आहे; ते सांध्यांत स्फटिक (गाउट) किंवा मुतखडा तयार करू शकते.",
             "ta": "உங்கள் இரத்தத்தில் யூரிக் அமிலம் அதிகம்; இது மூட்டுகளில் படிகங்களாக (கீல்வாதம்) அல்லது சிறுநீரகக் கல்லாக மாறலாம்.",
             "bn": "আপনার রক্তে ইউরিক অ্যাসিড বেশি; এটি গাঁটে স্ফটিক (গেঁটে বাত) বা কিডনিতে পাথর তৈরি করতে পারে।",
             "te": "మీ రక్తంలో యూరిక్ యాసిడ్ ఎక్కువగా ఉంది; ఇది కీళ్లలో స్ఫటికాలు (గౌట్) లేదా కిడ్నీ రాళ్లను ఏర్పరచవచ్చు.",
             "gu": "તમારા લોહીમાં યુરિક એસિડ વધારે છે; તે સાંધામાં સ્ફટિક (ગાઉટ) અથવા કિડનીમાં પથરી બનાવી શકે છે.",
             "kn": "ನಿಮ್ಮ ರಕ್ತದಲ್ಲಿ ಯೂರಿಕ್ ಆಮ್ಲ ಹೆಚ್ಚಾಗಿದೆ; ಇದು ಕೀಲುಗಳಲ್ಲಿ ಹರಳುಗಳನ್ನು (ಗೌಟ್) ಅಥವಾ ಮೂತ್ರಪಿಂಡದ ಕಲ್ಲುಗಳನ್ನು ಉಂಟುಮಾಡಬಹುದು.",
             "ml": "നിങ്ങളുടെ രക്തത്തിൽ യൂറിക് ആസിഡ് കൂടുതലാണ്; ഇത് സന്ധികളിൽ പരലുകളായി (ഗൗട്ട്) അല്ലെങ്കിൽ വൃക്കയിലെ കല്ലുകളായി മാറാം.",
         }),
    _lab("lab_vit_d_low", "Vitamin D Deficiency", ["low vitamin D", "25-OH vitamin D low", "hypovitaminosis D"],
         "opd_orthopedics", "routine", {
             "en": "Your vitamin D is low, which can weaken bones and cause body aches; sunlight, diet and supplements as advised can correct it.",
             "hi": "आपका विटामिन डी कम है, जिससे हड्डियां कमज़ोर और बदन में दर्द हो सकता है; धूप, आहार और डॉक्टर की सलाह से सप्लीमेंट इसे ठीक कर सकते हैं।",
             "mr": "तुमचे व्हिटॅमिन डी कमी आहे, ज्यामुळे हाडे कमजोर होऊन अंगदुखी होऊ शकते; सूर्यप्रकाश, आहार व सल्ल्यानुसार पूरक औषधांनी ते सुधारते.",
             "ta": "உங்கள் வைட்டமின் டி குறைவாக உள்ளது; இதனால் எலும்புகள் பலவீனமடைந்து உடல் வலி ஏற்படலாம்; சூரிய ஒளி, உணவு, மருத்துவர் ஆலோசனைப்படி சப்ளிமென்ட் மூலம் சரிசெய்யலாம்.",
             "bn": "আপনার ভিটামিন ডি কম, যাতে হাড় দুর্বল হয়ে গা ব্যথা হতে পারে; রোদ, খাবার ও পরামর্শমতো সাপ্লিমেন্টে এটি ঠিক হয়।",
             "te": "మీ విటమిన్ డి తక్కువగా ఉంది; దీనివల్ల ఎముకలు బలహీనపడి ఒళ్ళు నొప్పులు రావచ్చు; ఎండ, ఆహారం, సలహా మేరకు సప్లిమెంట్లతో సరిచేయవచ్చు.",
             "gu": "તમારું વિટામિન ડી ઓછું છે, જેનાથી હાડકાં નબળાં પડી શરીરમાં દુખાવો થઈ શકે છે; તડકો, આહાર અને સલાહ મુજબ સપ્લિમેન્ટથી તે સુધરે છે.",
             "kn": "ನಿಮ್ಮ ವಿಟಮಿನ್ ಡಿ ಕಡಿಮೆಯಾಗಿದೆ; ಇದರಿಂದ ಮೂಳೆಗಳು ದುರ್ಬಲವಾಗಿ ಮೈ ನೋವು ಬರಬಹುದು; ಬಿಸಿಲು, ಆಹಾರ ಮತ್ತು ಸಲಹೆಯಂತೆ ಪೂರಕಗಳಿಂದ ಸರಿಪಡಿಸಬಹುದು.",
             "ml": "നിങ്ങളുടെ വിറ്റാമിൻ ഡി കുറവാണ്; ഇത് എല്ലുകളെ ദുർബലമാക്കി ശരീരവേദന ഉണ്ടാക്കാം; വെയിൽ, ഭക്ഷണം, നിർദ്ദേശിച്ച സപ്ലിമെന്റുകൾ എന്നിവയിലൂടെ പരിഹരിക്കാം.",
         }),
    _lab("lab_b12_low", "Vitamin B12 Deficiency", ["low B12", "low cobalamin", "macrocytic anaemia"],
         "opd_general_medicine", "routine", {
             "en": "Your vitamin B12 is low, common in vegetarians, and can cause tiredness, tingling in hands and feet, and memory problems.",
             "hi": "आपका विटामिन बी12 कम है, जो शाकाहारियों में आम है, और इससे थकान, हाथ-पैरों में झुनझुनी और याददाश्त की समस्या हो सकती है।",
             "mr": "तुमचे व्हिटॅमिन बी12 कमी आहे, जे शाकाहारी लोकांत सामान्य आहे, आणि त्यामुळे थकवा, हातापायांना मुंग्या व स्मरणशक्तीचा त्रास होऊ शकतो.",
             "ta": "உங்கள் வைட்டமின் பி12 குறைவு; இது சைவ உணவு உண்பவர்களிடம் பொதுவானது; சோர்வு, கை கால் மரத்துப்போதல், ஞாபகமறதி ஏற்படலாம்.",
             "bn": "আপনার ভিটামিন বি১২ কম, যা নিরামিষাশীদের মধ্যে সাধারণ, এবং এতে ক্লান্তি, হাত-পায়ে ঝিনঝিন ও স্মৃতির সমস্যা হতে পারে।",
             "te": "మీ విటమిన్ బి12 తక్కువగా ఉంది; ఇది శాకాహారుల్లో సాధారణం; అలసట, చేతులు కాళ్లలో తిమ్మిర్లు, జ్ఞాపకశక్తి సమస్యలు రావచ్చు.",
             "gu": "તમારું વિટામિન બી12 ઓછું છે, જે શાકાહારીઓમાં સામાન્ય છે, અને તેનાથી થાક, હાથ-પગમાં ઝણઝણાટી અને યાદશક્તિની તકલીફ થઈ શકે છે.",
             "kn": "ನಿಮ್ಮ ವಿಟಮಿನ್ ಬಿ12 ಕಡಿಮೆಯಾಗಿದೆ; ಇದು ಸಸ್ಯಾಹಾರಿಗಳಲ್ಲಿ ಸಾಮಾನ್ಯ; ಆಯಾಸ, ಕೈಕಾಲುಗಳಲ್ಲಿ ಜುಮ್ಮೆನಿಸುವಿಕೆ ಮತ್ತು ನೆನಪಿನ ಸಮಸ್ಯೆ ಉಂಟಾಗಬಹುದು.",
             "ml": "നിങ്ങളുടെ വിറ്റാമിൻ ബി12 കുറവാണ്; ഇത് സസ്യാഹാരികളിൽ സാധാരണമാണ്; ക്ഷീണം, കൈകാലുകളിൽ തരിപ്പ്, ഓർമ്മക്കുറവ് എന്നിവ ഉണ്ടാകാം.",
         }),
    _lab("lab_proteinuria", "Proteinuria", ["protein in urine", "albuminuria", "urine albumin positive"],
         "opd_nephrology", "soon", {
             "en": "Protein is leaking into your urine, an early sign that the kidneys' filters may be damaged, often from diabetes or high BP.",
             "hi": "आपके पेशाब में प्रोटीन जा रहा है, जो किडनी के फिल्टर खराब होने का शुरुआती संकेत है, अक्सर मधुमेह या हाई बीपी के कारण।",
             "mr": "तुमच्या लघवीतून प्रथिने जात आहेत, हे किडनीचे गाळणी खराब होण्याचे सुरुवातीचे लक्षण आहे, बहुधा मधुमेह किंवा उच्च रक्तदाबामुळे.",
             "ta": "உங்கள் சிறுநீரில் புரதம் வெளியேறுகிறது; இது சிறுநீரக வடிகட்டிகள் பாதிக்கப்படுவதன் ஆரம்ப அறிகுறி, பெரும்பாலும் நீரிழிவு அல்லது உயர் இரத்த அழுத்தத்தால்.",
             "bn": "আপনার প্রস্রাবে প্রোটিন বেরিয়ে যাচ্ছে, যা কিডনির ছাঁকনি ক্ষতিগ্রস্ত হওয়ার প্রাথমিক লক্ষণ, প্রায়ই ডায়াবেটিস বা উচ্চ রক্তচাপের কারণে।",
             "te": "మీ మూత్రంలో ప్రోటీన్ పోతోంది; ఇది కిడ్నీ ఫిల్టర్లు దెబ్బతింటున్నాయనే తొలి సంకేతం, తరచుగా మధుమేహం లేదా అధిక రక్తపోటు వల్ల.",
             "gu": "તમારા પેશાબમાં પ્રોટીન જઈ રહ્યું છે, જે કિડનીના ફિલ્ટર ખરાબ થવાનો શરૂઆતનો સંકેત છે, ઘણીવાર ડાયાબિટીસ કે હાઈ બીપીને કારણે.",
             "kn": "ನಿಮ್ಮ ಮೂತ್ರದಲ್ಲಿ ಪ್ರೋಟೀನ್ ಸೋರುತ್ತಿದೆ; ಇದು ಮೂತ್ರಪಿಂಡದ ಶೋಧಕಗಳಿಗೆ ಹಾನಿಯ ಆರಂಭಿಕ ಸೂಚನೆ, ಹೆಚ್ಚಾಗಿ ಮಧುಮೇಹ ಅಥವಾ ಅಧಿಕ ರಕ್ತದೊತ್ತಡದಿಂದ.",
             "ml": "നിങ്ങളുടെ മൂത്രത്തിൽ പ്രോട്ടീൻ പോകുന്നു; ഇത് വൃക്കയുടെ അരിപ്പകൾക്ക് കേടുപാട് സംഭവിക്കുന്നതിന്റെ ആദ്യ ലക്ഷണമാണ്, പലപ്പോഴും പ്രമേഹമോ ഉയർന്ന രക്തസമ്മർദ്ദമോ മൂലം.",
         }),
    _lab("lab_pus_cells_urine", "Pus Cells in Urine", ["pyuria", "urine routine pus cells raised", "urinary tract infection", "UTI"],
         "opd_urology", "soon", {
             "en": "Pus cells in urine usually mean a urinary tract infection, which needs a urine culture and the right antibiotic.",
             "hi": "पेशाब में पस सेल्स का आमतौर पर मतलब मूत्र मार्ग का संक्रमण (यूटीआई) है, जिसके लिए यूरिन कल्चर और सही एंटीबायोटिक की ज़रूरत है।",
             "mr": "लघवीत पू पेशी म्हणजे सहसा मूत्रमार्गाचा संसर्ग, ज्यासाठी युरिन कल्चर व योग्य प्रतिजैविक आवश्यक आहे.",
             "ta": "சிறுநீரில் சீழ் அணுக்கள் இருப்பது பொதுவாக சிறுநீர்ப் பாதை தொற்றைக் குறிக்கும்; இதற்கு சிறுநீர் கல்ச்சர் பரிசோதனையும் சரியான ஆன்டிபயாடிக்கும் தேவை.",
             "bn": "প্রস্রাবে পুঁজ কোষ সাধারণত মূত্রনালীর সংক্রমণ বোঝায়, যার জন্য ইউরিন কালচার ও সঠিক অ্যান্টিবায়োটিক দরকার।",
             "te": "మూత్రంలో చీము కణాలు సాధారణంగా మూత్రనాళ ఇన్ఫెక్షన్‌ను సూచిస్తాయి; దీనికి యూరిన్ కల్చర్, సరైన యాంటీబయాటిక్ అవసరం.",
             "gu": "પેશાબમાં પરુના કોષોનો સામાન્ય અર્થ મૂત્રમાર્ગનો ચેપ છે, જેના માટે યુરિન કલ્ચર અને યોગ્ય એન્ટિબાયોટિક જરૂરી છે.",
             "kn": "ಮೂತ್ರದಲ್ಲಿ ಕೀವು ಕೋಶಗಳು ಸಾಮಾನ್ಯವಾಗಿ ಮೂತ್ರನಾಳದ ಸೋಂಕನ್ನು ಸೂಚಿಸುತ್ತವೆ; ಇದಕ್ಕೆ ಮೂತ್ರ ಕಲ್ಚರ್ ಮತ್ತು ಸರಿಯಾದ ಪ್ರತಿಜೀವಕ ಬೇಕು.",
             "ml": "മൂത്രത്തിലെ പഴുപ്പ് കോശങ്ങൾ സാധാരണയായി മൂത്രനാളിയിലെ അണുബാധയെ സൂചിപ്പിക്കുന്നു; ഇതിന് യൂറിൻ കൾച്ചറും ശരിയായ ആന്റിബയോട്ടിക്കും ആവശ്യമാണ്.",
         }),
    _lab("lab_dengue_ns1", "Dengue NS1 Antigen Positive", ["NS1 positive", "dengue positive", "dengue IgM reactive"],
         "opd_general_medicine", "urgent", {
             "en": "The test shows you have dengue infection; drink plenty of fluids, take only paracetamol, and get platelets monitored at a hospital.",
             "hi": "जांच से पता चलता है कि आपको डेंगू है; खूब तरल पिएं, केवल पैरासिटामोल लें और अस्पताल में प्लेटलेट्स की निगरानी करवाएं।",
             "mr": "तपासणीनुसार तुम्हाला डेंग्यू झाला आहे; भरपूर पाणी प्या, फक्त पॅरासिटामॉल घ्या आणि रुग्णालयात प्लेटलेट्सची तपासणी करा.",
             "ta": "பரிசோதனையில் உங்களுக்கு டெங்கு தொற்று உள்ளது; நிறைய திரவம் குடிக்கவும், பாராசிட்டமால் மட்டும் எடுக்கவும், மருத்துவமனையில் தட்டணுக்களைக் கண்காணிக்கவும்.",
             "bn": "পরীক্ষায় দেখা যাচ্ছে আপনার ডেঙ্গি হয়েছে; প্রচুর তরল খান, শুধু প্যারাসিটামল নিন এবং হাসপাতালে প্লেটলেট পর্যবেক্ষণ করান।",
             "te": "పరీక్ష ప్రకారం మీకు డెంగ్యూ ఉంది; ఎక్కువగా ద్రవాలు తాగండి, పారాసిటమాల్ మాత్రమే వాడండి, ఆసుపత్రిలో ప్లేట్‌లెట్లను పర్యవేక్షించుకోండి.",
             "gu": "તપાસ બતાવે છે કે તમને ડેન્ગ્યુ છે; પુષ્કળ પ્રવાહી પીઓ, ફક્ત પેરાસિટામોલ લો અને હોસ્પિટલમાં પ્લેટલેટ્સની દેખરેખ રખાવો.",
             "kn": "ಪರೀಕ್ಷೆಯ ಪ್ರಕಾರ ನಿಮಗೆ ಡೆಂಗ್ಯೂ ಸೋಂಕು ಇದೆ; ಹೆಚ್ಚು ದ್ರವ ಕುಡಿಯಿರಿ, ಪ್ಯಾರಸಿಟಮಾಲ್ ಮಾತ್ರ ತೆಗೆದುಕೊಳ್ಳಿ ಮತ್ತು ಆಸ್ಪತ್ರೆಯಲ್ಲಿ ಪ್ಲೇಟ್‌ಲೆಟ್ ಪರಿಶೀಲಿಸಿಕೊಳ್ಳಿ.",
             "ml": "പരിശോധനയിൽ നിങ്ങൾക്ക് ഡെങ്കി അണുബാധയുണ്ട്; ധാരാളം വെള്ളം കുടിക്കുക, പാരസെറ്റമോൾ മാത്രം കഴിക്കുക, ആശുപത്രിയിൽ പ്ലേറ്റ്‌ലെറ്റ് നിരീക്ഷിക്കുക.",
         }),
    _lab("lab_widal_positive", "Widal Test Positive", ["typhoid test positive", "S. typhi O H titre raised", "enteric fever"],
         "opd_general_medicine", "soon", {
             "en": "The Widal test suggests possible typhoid, but it can be falsely positive; a doctor should confirm, ideally with a blood culture.",
             "hi": "वाइडल जांच टाइफाइड की संभावना बताती है, पर यह गलत पॉज़िटिव भी हो सकती है; डॉक्टर को, बेहतर हो ब्लड कल्चर से, पुष्टि करनी चाहिए।",
             "mr": "वायडल तपासणी टायफॉइडची शक्यता दर्शवते, पण ती चुकीची पॉझिटिव्ह असू शकते; डॉक्टरांनी शक्यतो ब्लड कल्चरने खात्री करावी.",
             "ta": "வைடால் பரிசோதனை டைபாய்டு இருக்கலாம் எனக் காட்டுகிறது, ஆனால் இது தவறாகவும் நேர்மறையாக வரலாம்; மருத்துவர் இரத்த கல்ச்சர் மூலம் உறுதி செய்வது நல்லது.",
             "bn": "ভাইডাল পরীক্ষা টাইফয়েডের সম্ভাবনা দেখায়, তবে এটি ভুলভাবে পজিটিভ হতে পারে; ডাক্তারকে, ভালো হয় ব্লাড কালচার দিয়ে, নিশ্চিত করতে হবে।",
             "te": "వైడల్ పరీక్ష టైఫాయిడ్ ఉండవచ్చని సూచిస్తుంది, కానీ ఇది తప్పుగా పాజిటివ్ రావచ్చు; డాక్టర్ బ్లడ్ కల్చర్‌తో నిర్ధారించడం మంచిది.",
             "gu": "વાઇડલ ટેસ્ટ ટાઇફોઇડની શક્યતા બતાવે છે, પણ તે ખોટો પોઝિટિવ પણ હોઈ શકે છે; ડૉક્ટરે શક્ય હોય તો બ્લડ કલ્ચરથી પુષ્ટિ કરવી જોઈએ.",
             "kn": "ವೈಡಾಲ್ ಪರೀಕ್ಷೆ ಟೈಫಾಯಿಡ್ ಸಾಧ್ಯತೆಯನ್ನು ತೋರಿಸುತ್ತದೆ, ಆದರೆ ಇದು ತಪ್ಪಾಗಿ ಪಾಸಿಟಿವ್ ಬರಬಹುದು; ವೈದ್ಯರು ರಕ್ತ ಕಲ್ಚರ್ ಮೂಲಕ ದೃಢಪಡಿಸುವುದು ಉತ್ತಮ.",
             "ml": "വൈഡൽ പരിശോധന ടൈഫോയ്ഡ് സാധ്യത കാണിക്കുന്നു, പക്ഷേ ഇത് തെറ്റായി പോസിറ്റീവ് ആകാം; ഡോക്ടർ ബ്ലഡ് കൾച്ചർ വഴി ഉറപ്പാക്കുന്നതാണ് നല്ലത്.",
         }),
    _lab("lab_malaria_positive", "Malaria Parasite Seen", ["MP positive", "P. vivax positive", "P. falciparum positive", "malaria RDT positive"],
         "opd_general_medicine", "urgent", {
             "en": "Malaria parasites were found in your blood; start the full treatment given free at government centres without delay.",
             "hi": "आपके खून में मलेरिया के परजीवी पाए गए हैं; सरकारी केंद्रों पर मुफ्त मिलने वाला पूरा इलाज बिना देरी शुरू करें।",
             "mr": "तुमच्या रक्तात मलेरियाचे परजीवी आढळले आहेत; सरकारी केंद्रांवर मोफत मिळणारे पूर्ण उपचार विलंब न करता सुरू करा.",
             "ta": "உங்கள் இரத்தத்தில் மலேரியா ஒட்டுண்ணிகள் கண்டறியப்பட்டுள்ளன; அரசு மையங்களில் இலவசமாக வழங்கப்படும் முழு சிகிச்சையைத் தாமதமின்றித் தொடங்கவும்.",
             "bn": "আপনার রক্তে ম্যালেরিয়ার পরজীবী পাওয়া গেছে; সরকারি কেন্দ্রে বিনামূল্যে দেওয়া সম্পূর্ণ চিকিৎসা দেরি না করে শুরু করুন।",
             "te": "మీ రక్తంలో మలేరియా పరాన్నజీవులు కనిపించాయి; ప్రభుత్వ కేంద్రాల్లో ఉచితంగా ఇచ్చే పూర్తి చికిత్సను ఆలస్యం లేకుండా ప్రారంభించండి.",
             "gu": "તમારા લોહીમાં મેલેરિયાના પરોપજીવી મળ્યા છે; સરકારી કેન્દ્રો પર મફત મળતી સંપૂર્ણ સારવાર વિલંબ વિના શરૂ કરો.",
             "kn": "ನಿಮ್ಮ ರಕ್ತದಲ್ಲಿ ಮಲೇರಿಯಾ ಪರಾವಲಂಬಿಗಳು ಕಂಡುಬಂದಿವೆ; ಸರ್ಕಾರಿ ಕೇಂದ್ರಗಳಲ್ಲಿ ಉಚಿತವಾಗಿ ನೀಡುವ ಪೂರ್ಣ ಚಿಕಿತ್ಸೆಯನ್ನು ತಡಮಾಡದೆ ಆರಂಭಿಸಿ.",
             "ml": "നിങ്ങളുടെ രക്തത്തിൽ മലേറിയ പരാദങ്ങളെ കണ്ടെത്തി; സർക്കാർ കേന്ദ്രങ്ങളിൽ സൗജന്യമായി ലഭിക്കുന്ന പൂർണ്ണ ചികിത്സ വൈകാതെ ആരംഭിക്കുക.",
         }),
    _lab("lab_esr_high", "Raised ESR", ["high ESR", "erythrocyte sedimentation rate raised"],
         "opd_general_medicine", "routine", {
             "en": "A high ESR is a non-specific sign of inflammation or infection somewhere in the body; the doctor will look for the cause.",
             "hi": "ईएसआर ज़्यादा होना शरीर में कहीं सूजन या संक्रमण का एक सामान्य संकेत है; डॉक्टर इसका कारण खोजेंगे।",
             "mr": "ईएसआर जास्त असणे हे शरीरात कुठेतरी सूज किंवा संसर्ग असल्याचे सर्वसाधारण लक्षण आहे; डॉक्टर कारण शोधतील.",
             "ta": "ESR அதிகமாக இருப்பது உடலில் எங்கோ வீக்கம் அல்லது தொற்று உள்ளதற்கான பொதுவான அறிகுறி; மருத்துவர் காரணத்தைக் கண்டறிவார்.",
             "bn": "ESR বেশি হওয়া শরীরে কোথাও প্রদাহ বা সংক্রমণের একটি সাধারণ লক্ষণ; ডাক্তার কারণ খুঁজে দেখবেন।",
             "te": "ESR ఎక్కువగా ఉండటం శరీరంలో ఎక్కడో వాపు లేదా ఇన్ఫెక్షన్ ఉందనే సాధారణ సంకేతం; డాక్టర్ కారణాన్ని కనుగొంటారు.",
             "gu": "ESR વધારે હોવું શરીરમાં ક્યાંક સોજો કે ચેપનો સામાન્ય સંકેત છે; ડૉક્ટર તેનું કારણ શોધશે.",
             "kn": "ESR ಹೆಚ್ಚಾಗಿರುವುದು ದೇಹದಲ್ಲಿ ಎಲ್ಲೋ ಉರಿಯೂತ ಅಥವಾ ಸೋಂಕಿನ ಸಾಮಾನ್ಯ ಸೂಚನೆ; ವೈದ್ಯರು ಕಾರಣವನ್ನು ಹುಡುಕುತ್ತಾರೆ.",
             "ml": "ESR കൂടുന്നത് ശരീരത്തിൽ എവിടെയോ വീക്കമോ അണുബാധയോ ഉണ്ടെന്നതിന്റെ പൊതുവായ ലക്ഷണമാണ്; ഡോക്ടർ കാരണം കണ്ടെത്തും.",
         }),
    _lab("lab_crp_high", "Raised CRP", ["high C-reactive protein", "CRP positive"],
         "opd_general_medicine", "soon", {
             "en": "CRP is a protein that rises with infection or inflammation; a high value means the doctor should look for an active cause.",
             "hi": "सीआरपी एक प्रोटीन है जो संक्रमण या सूजन में बढ़ता है; ज़्यादा होने पर डॉक्टर को सक्रिय कारण खोजना चाहिए।",
             "mr": "सीआरपी हे प्रथिन संसर्ग किंवा सुजेमध्ये वाढते; जास्त असल्यास डॉक्टरांनी सक्रिय कारण शोधले पाहिजे.",
             "ta": "CRP என்பது தொற்று அல்லது வீக்கத்தின் போது அதிகரிக்கும் புரதம்; அதிகமாக இருந்தால் மருத்துவர் செயலில் உள்ள காரணத்தைத் தேட வேண்டும்.",
             "bn": "CRP একটি প্রোটিন যা সংক্রমণ বা প্রদাহে বাড়ে; বেশি হলে ডাক্তারকে সক্রিয় কারণ খুঁজতে হবে।",
             "te": "CRP అనేది ఇన్ఫెక్షన్ లేదా వాపులో పెరిగే ప్రోటీన్; ఎక్కువగా ఉంటే డాక్టర్ అసలు కారణాన్ని వెతకాలి.",
             "gu": "CRP એક પ્રોટીન છે જે ચેપ કે સોજામાં વધે છે; વધારે હોય તો ડૉક્ટરે સક્રિય કારણ શોધવું જોઈએ.",
             "kn": "CRP ಸೋಂಕು ಅಥವಾ ಉರಿಯೂತದಲ್ಲಿ ಹೆಚ್ಚುವ ಪ್ರೋಟೀನ್; ಹೆಚ್ಚಾಗಿದ್ದರೆ ವೈದ್ಯರು ಸಕ್ರಿಯ ಕಾರಣವನ್ನು ಹುಡುಕಬೇಕು.",
             "ml": "അണുബാധയിലോ വീക്കത്തിലോ കൂടുന്ന ഒരു പ്രോട്ടീനാണ് CRP; കൂടുതലാണെങ്കിൽ ഡോക്ടർ സജീവമായ കാരണം അന്വേഷിക്കണം.",
         }),
    _lab("lab_hyponatremia", "Hyponatremia", ["low sodium", "serum sodium low", "Na low"],
         "opd_general_medicine", "urgent", {
             "en": "The sodium (salt) level in your blood is low, which can cause confusion, weakness or fits, especially in the elderly, and needs prompt care.",
             "hi": "आपके खून में सोडियम (नमक) का स्तर कम है, जिससे खासकर बुज़ुर्गों में भ्रम, कमज़ोरी या दौरे हो सकते हैं, तुरंत इलाज ज़रूरी है।",
             "mr": "तुमच्या रक्तातील सोडियम (मीठ) कमी आहे, ज्यामुळे विशेषतः वृद्धांमध्ये गोंधळ, अशक्तपणा किंवा फिट येऊ शकते; त्वरित उपचार आवश्यक.",
             "ta": "உங்கள் இரத்தத்தில் சோடியம் (உப்பு) அளவு குறைவு; குறிப்பாக முதியவர்களுக்கு குழப்பம், பலவீனம் அல்லது வலிப்பு ஏற்படலாம், உடனடி சிகிச்சை தேவை.",
             "bn": "আপনার রক্তে সোডিয়াম (লবণ) কম, যা বিশেষ করে বয়স্কদের বিভ্রান্তি, দুর্বলতা বা খিঁচুনি ঘটাতে পারে; দ্রুত চিকিৎসা দরকার।",
             "te": "మీ రక్తంలో సోడియం (ఉప్పు) స్థాయి తక్కువగా ఉంది; ముఖ్యంగా వృద్ధుల్లో గందరగోళం, బలహీనత లేదా మూర్ఛ రావచ్చు, వెంటనే చికిత్స అవసరం.",
             "gu": "તમારા લોહીમાં સોડિયમ (મીઠું) ઓછું છે, જે ખાસ કરીને વૃદ્ધોમાં ગૂંચવણ, નબળાઈ કે આંચકી લાવી શકે છે; તરત સારવાર જરૂરી છે.",
             "kn": "ನಿಮ್ಮ ರಕ್ತದಲ್ಲಿ ಸೋಡಿಯಂ (ಉಪ್ಪು) ಮಟ್ಟ ಕಡಿಮೆಯಾಗಿದೆ; ವಿಶೇಷವಾಗಿ ವೃದ್ಧರಲ್ಲಿ ಗೊಂದಲ, ದೌರ್ಬಲ್ಯ ಅಥವಾ ಸೆಳೆತ ಉಂಟಾಗಬಹುದು, ತಕ್ಷಣ ಚಿಕಿತ್ಸೆ ಬೇಕು.",
             "ml": "നിങ്ങളുടെ രക്തത്തിലെ സോഡിയം (ഉപ്പ്) കുറവാണ്; പ്രത്യേകിച്ച് പ്രായമായവരിൽ ആശയക്കുഴപ്പം, ബലഹീനത, അപസ്മാരം എന്നിവ ഉണ്ടാകാം, ഉടൻ ചികിത്സ വേണം.",
         }),
    _lab("lab_hyperkalemia", "Hyperkalemia", ["high potassium", "serum potassium raised", "K high"],
         "opd_nephrology", "urgent", {
             "en": "The potassium level in your blood is high, which can disturb the heartbeat; this needs same-day medical attention, often linked to kidney disease.",
             "hi": "आपके खून में पोटैशियम ज़्यादा है, जो दिल की धड़कन बिगाड़ सकता है; इसके लिए उसी दिन इलाज ज़रूरी है, अक्सर यह किडनी रोग से जुड़ा होता है।",
             "mr": "तुमच्या रक्तात पोटॅशियम जास्त आहे, जे हृदयाचे ठोके बिघडवू शकते; त्याच दिवशी उपचार आवश्यक, बहुधा किडनी आजाराशी संबंधित.",
             "ta": "உங்கள் இரத்தத்தில் பொட்டாசியம் அதிகம்; இது இதயத் துடிப்பைப் பாதிக்கலாம்; அன்றே மருத்துவ கவனம் தேவை, பெரும்பாலும் சிறுநீரக நோயுடன் தொடர்புடையது.",
             "bn": "আপনার রক্তে পটাশিয়াম বেশি, যা হৃদস্পন্দন বিগড়ে দিতে পারে; একই দিনে চিকিৎসা দরকার, প্রায়ই কিডনি রোগের সঙ্গে যুক্ত।",
             "te": "మీ రక్తంలో పొటాషియం ఎక్కువగా ఉంది; ఇది గుండె లయను దెబ్బతీయవచ్చు; అదే రోజు వైద్య సహాయం అవసరం, తరచుగా కిడ్నీ వ్యాధితో ముడిపడి ఉంటుంది.",
             "gu": "તમારા લોહીમાં પોટેશિયમ વધારે છે, જે હૃદયના ધબકારા બગાડી શકે છે; તે જ દિવસે સારવાર જરૂરી છે, ઘણીવાર કિડનીના રોગ સાથે જોડાયેલું.",
             "kn": "ನಿಮ್ಮ ರಕ್ತದಲ್ಲಿ ಪೊಟ್ಯಾಸಿಯಮ್ ಹೆಚ್ಚಾಗಿದೆ; ಇದು ಹೃದಯ ಬಡಿತವನ್ನು ಏರುಪೇರು ಮಾಡಬಹುದು; ಅದೇ ದಿನ ವೈದ್ಯಕೀಯ ಗಮನ ಬೇಕು, ಹೆಚ್ಚಾಗಿ ಮೂತ್ರಪಿಂಡ ರೋಗಕ್ಕೆ ಸಂಬಂಧಿಸಿದೆ.",
             "ml": "നിങ്ങളുടെ രക്തത്തിൽ പൊട്ടാസ്യം കൂടുതലാണ്; ഇത് ഹൃദയമിടിപ്പിനെ തകരാറിലാക്കാം; അന്നുതന്നെ ചികിത്സ വേണം, പലപ്പോഴും വൃക്കരോഗവുമായി ബന്ധപ്പെട്ടതാണ്.",
         }),
    _lab("lab_ecg_lvh", "Left Ventricular Hypertrophy on ECG", ["LVH", "LVH pattern", "thickened heart muscle"],
         "opd_cardiology", "soon", {
             "en": "The ECG suggests the main pumping chamber of the heart has thickened, usually from long-standing high blood pressure.",
             "hi": "ईसीजी से लगता है कि दिल का मुख्य पंपिंग कक्ष मोटा हो गया है, जो आमतौर पर लंबे समय से हाई बीपी के कारण होता है।",
             "mr": "ईसीजीनुसार हृदयाचा मुख्य पंपिंग कप्पा जाड झाला आहे, जे सहसा दीर्घकाळ उच्च रक्तदाबामुळे होते.",
             "ta": "இதயத்தின் முக்கிய இரத்தம் செலுத்தும் அறை தடித்துள்ளதாக ECG காட்டுகிறது; இது பொதுவாக நீண்டகால உயர் இரத்த அழுத்தத்தால் ஏற்படுகிறது.",
             "bn": "ইসিজি অনুযায়ী হৃদপিণ্ডের প্রধান পাম্পিং প্রকোষ্ঠ পুরু হয়ে গেছে, সাধারণত দীর্ঘদিনের উচ্চ রক্তচাপের কারণে।",
             "te": "గుండెలోని ప్రధాన పంపింగ్ గది మందంగా మారిందని ECG సూచిస్తోంది; ఇది సాధారణంగా దీర్ఘకాల అధిక రక్తపోటు వల్ల వస్తుంది.",
             "gu": "ઈસીજી મુજબ હૃદયનું મુખ્ય પંપિંગ ખાનું જાડું થયું છે, જે સામાન્ય રીતે લાંબા સમયના હાઈ બીપીને કારણે થાય છે.",
             "kn": "ಹೃದಯದ ಮುಖ್ಯ ಪಂಪಿಂಗ್ ಕೋಣೆ ದಪ್ಪವಾಗಿದೆ ಎಂದು ECG ಸೂಚಿಸುತ್ತದೆ; ಇದು ಸಾಮಾನ್ಯವಾಗಿ ದೀರ್ಘಕಾಲದ ಅಧಿಕ ರಕ್ತದೊತ್ತಡದಿಂದ ಆಗುತ್ತದೆ.",
             "ml": "ഹൃദയത്തിന്റെ പ്രധാന പമ്പിംഗ് അറ കട്ടിയായതായി ഇസിജി സൂചിപ്പിക്കുന്നു; ഇത് സാധാരണയായി ദീർഘകാല ഉയർന്ന രക്തസമ്മർദ്ദം മൂലമാണ്.",
         }),
    _lab("lab_cardiomegaly", "Cardiomegaly on Chest X-ray", ["enlarged heart", "CTR increased", "cardiac enlargement"],
         "opd_cardiology", "soon", {
             "en": "The chest X-ray shows the heart looks larger than normal, which needs an echocardiogram to find out why.",
             "hi": "छाती के एक्स-रे में दिल सामान्य से बड़ा दिख रहा है; कारण जानने के लिए इकोकार्डियोग्राम की ज़रूरत है।",
             "mr": "छातीच्या एक्स-रेमध्ये हृदय सामान्यपेक्षा मोठे दिसत आहे; कारण जाणण्यासाठी इकोकार्डिओग्राम आवश्यक आहे.",
             "ta": "மார்பு எக்ஸ்-ரேயில் இதயம் இயல்பை விட பெரிதாகத் தெரிகிறது; காரணம் அறிய எக்கோகார்டியோகிராம் தேவை.",
             "bn": "বুকের এক্স-রেতে হৃদপিণ্ড স্বাভাবিকের চেয়ে বড় দেখাচ্ছে; কারণ জানতে ইকোকার্ডিওগ্রাম দরকার।",
             "te": "ఛాతీ ఎక్స్-రేలో గుండె సాధారణం కంటే పెద్దదిగా కనిపిస్తోంది; కారణం తెలుసుకోవడానికి ఎకోకార్డియోగ్రామ్ అవసరం.",
             "gu": "છાતીના એક્સ-રેમાં હૃદય સામાન્ય કરતાં મોટું દેખાય છે; કારણ જાણવા ઇકોકાર્ડિયોગ્રામ જરૂરી છે.",
             "kn": "ಎದೆಯ ಎಕ್ಸ್-ರೇಯಲ್ಲಿ ಹೃದಯ ಸಾಮಾನ್ಯಕ್ಕಿಂತ ದೊಡ್ಡದಾಗಿ ಕಾಣುತ್ತಿದೆ; ಕಾರಣ ತಿಳಿಯಲು ಎಕೋಕಾರ್ಡಿಯೋಗ್ರಾಮ್ ಬೇಕು.",
             "ml": "നെഞ്ചിന്റെ എക്സ്-റേയിൽ ഹൃദയം സാധാരണയേക്കാൾ വലുതായി കാണുന്നു; കാരണം അറിയാൻ എക്കോകാർഡിയോഗ്രാം ആവശ്യമാണ്.",
         }),
    _lab("lab_renal_calculus", "Renal Calculus on Ultrasound", ["kidney stone on USG", "nephrolithiasis", "ureteric calculus"],
         "opd_urology", "soon", {
             "en": "The ultrasound shows a stone in your kidney or urinary tract; size and position decide whether it can pass or needs removal.",
             "hi": "अल्ट्रासाउंड में आपकी किडनी या मूत्र मार्ग में पथरी दिखी है; उसका आकार और स्थान तय करता है कि वह निकल जाएगी या निकालनी पड़ेगी।",
             "mr": "सोनोग्राफीमध्ये तुमच्या किडनी किंवा मूत्रमार्गात खडा दिसला आहे; त्याचा आकार व जागा ठरवते की तो पडेल की काढावा लागेल.",
             "ta": "அல்ட்ராசவுண்டில் உங்கள் சிறுநீரகம் அல்லது சிறுநீர்ப் பாதையில் கல் தெரிகிறது; அதன் அளவும் இடமும் அது தானாக வெளியேறுமா அல்லது அகற்ற வேண்டுமா என்பதைத் தீர்மானிக்கும்.",
             "bn": "আল্ট্রাসাউন্ডে আপনার কিডনি বা মূত্রনালীতে পাথর দেখা গেছে; এর আকার ও অবস্থান ঠিক করবে এটি নিজে বেরোবে নাকি বের করতে হবে।",
             "te": "అల్ట్రాసౌండ్‌లో మీ కిడ్నీ లేదా మూత్రనాళంలో రాయి కనిపించింది; దాని పరిమాణం, స్థానం అది దానంతట అదే బయటకు వస్తుందా లేదా తీయాలా అనేది నిర్ణయిస్తాయి.",
             "gu": "સોનોગ્રાફીમાં તમારી કિડની કે મૂત્રમાર્ગમાં પથરી દેખાઈ છે; તેનું કદ અને સ્થાન નક્કી કરે છે કે તે નીકળી જશે કે કાઢવી પડશે.",
             "kn": "ಅಲ್ಟ್ರಾಸೌಂಡ್‌ನಲ್ಲಿ ನಿಮ್ಮ ಮೂತ್ರಪಿಂಡ ಅಥವಾ ಮೂತ್ರನಾಳದಲ್ಲಿ ಕಲ್ಲು ಕಂಡುಬಂದಿದೆ; ಅದರ ಗಾತ್ರ ಮತ್ತು ಸ್ಥಾನವು ಅದು ತಾನಾಗಿ ಹೊರಬರುತ್ತದೆಯೇ ಅಥವಾ ತೆಗೆಯಬೇಕೇ ಎಂದು ನಿರ್ಧರಿಸುತ್ತದೆ.",
             "ml": "അൾട്രാസൗണ്ടിൽ നിങ്ങളുടെ വൃക്കയിലോ മൂത്രനാളിയിലോ കല്ല് കാണുന്നു; അതിന്റെ വലിപ്പവും സ്ഥാനവും അത് സ്വയം പുറത്തുപോകുമോ നീക്കം ചെയ്യണോ എന്ന് തീരുമാനിക്കും.",
         }),
    _lab("lab_cholelithiasis", "Cholelithiasis (Gallstones)", ["gallstones on USG", "calculous cholecystitis", "gall bladder stone"],
         "opd_gastroenterology", "routine", {
             "en": "Stones were seen in your gall bladder; if they cause pain after fatty meals, surgery to remove the gall bladder may be advised.",
             "hi": "आपके पित्ताशय में पथरी दिखी है; अगर तला-भुना खाने के बाद दर्द होता है तो पित्ताशय निकालने का ऑपरेशन सुझाया जा सकता है।",
             "mr": "तुमच्या पित्ताशयात खडे दिसले आहेत; तेलकट जेवणानंतर दुखत असल्यास पित्ताशय काढण्याची शस्त्रक्रिया सुचवली जाऊ शकते.",
             "ta": "உங்கள் பித்தப்பையில் கற்கள் தெரிகின்றன; கொழுப்பு உணவுக்குப் பின் வலி ஏற்பட்டால் பித்தப்பையை அகற்றும் அறுவை சிகிச்சை பரிந்துரைக்கப்படலாம்.",
             "bn": "আপনার পিত্তথলিতে পাথর দেখা গেছে; তেল-চর্বিযুক্ত খাবারের পর ব্যথা হলে পিত্তথলি বাদ দেওয়ার অপারেশন পরামর্শ দেওয়া হতে পারে।",
             "te": "మీ పిత్తాశయంలో రాళ్లు కనిపించాయి; కొవ్వు ఆహారం తర్వాత నొప్పి వస్తే పిత్తాశయం తొలగించే శస్త్రచికిత్స సూచించవచ్చు.",
             "gu": "તમારી પિત્તાશયમાં પથરી દેખાઈ છે; તળેલું ખાધા પછી દુખાવો થાય તો પિત્તાશય કાઢવાનું ઓપરેશન સૂચવી શકાય છે.",
             "kn": "ನಿಮ್ಮ ಪಿತ್ತಕೋಶದಲ್ಲಿ ಕಲ್ಲುಗಳು ಕಂಡುಬಂದಿವೆ; ಕೊಬ್ಬಿನ ಆಹಾರದ ನಂತರ ನೋವು ಬಂದರೆ ಪಿತ್ತಕೋಶ ತೆಗೆಯುವ ಶಸ್ತ್ರಚಿಕಿತ್ಸೆ ಸೂಚಿಸಬಹುದು.",
             "ml": "നിങ്ങളുടെ പിത്തസഞ്ചിയിൽ കല്ലുകൾ കാണുന്നു; കൊഴുപ്പുള്ള ഭക്ഷണത്തിന് ശേഷം വേദനയുണ്ടെങ്കിൽ പിത്തസഞ്ചി നീക്കം ചെയ്യുന്ന ശസ്ത്രക്രിയ നിർദ്ദേശിച്ചേക്കാം.",
         }),
    _lab("lab_mtb_detected", "MTB Detected on Sputum NAAT", ["sputum AFB positive", "CBNAAT MTB detected", "TrueNat positive", "tuberculosis positive"],
         "opd_pulmonology", "urgent", {
             "en": "TB germs were found in your sputum; free treatment under the National TB Elimination Programme must be started and completed fully.",
             "hi": "आपके बलगम में टीबी के कीटाणु मिले हैं; राष्ट्रीय टीबी उन्मूलन कार्यक्रम के तहत मुफ्त इलाज शुरू करके पूरा करना ज़रूरी है।",
             "mr": "तुमच्या बेडक्यात क्षयरोगाचे जंतू आढळले आहेत; राष्ट्रीय क्षयरोग निर्मूलन कार्यक्रमांतर्गत मोफत उपचार सुरू करून पूर्ण करणे आवश्यक आहे.",
             "ta": "உங்கள் சளியில் காசநோய் கிருமிகள் கண்டறியப்பட்டுள்ளன; தேசிய காசநோய் ஒழிப்புத் திட்டத்தின் கீழ் இலவச சிகிச்சையைத் தொடங்கி முழுமையாக முடிக்க வேண்டும்.",
             "bn": "আপনার কফে যক্ষ্মার জীবাণু পাওয়া গেছে; জাতীয় যক্ষ্মা নির্মূল কর্মসূচির অধীনে বিনামূল্যে চিকিৎসা শুরু করে সম্পূর্ণ করতে হবে।",
             "te": "మీ కఫంలో క్షయ క్రిములు కనిపించాయి; జాతీయ క్షయ నిర్మూలన కార్యక్రమం కింద ఉచిత చికిత్స ప్రారంభించి పూర్తి చేయాలి.",
             "gu": "તમારા ગળફામાં ટીબીના જંતુ મળ્યા છે; રાષ્ટ્રીય ટીબી નાબૂદી કાર્યક્રમ હેઠળ મફત સારવાર શરૂ કરીને પૂરી કરવી જરૂરી છે.",
             "kn": "ನಿಮ್ಮ ಕಫದಲ್ಲಿ ಕ್ಷಯ ರೋಗಾಣುಗಳು ಕಂಡುಬಂದಿವೆ; ರಾಷ್ಟ್ರೀಯ ಕ್ಷಯ ನಿರ್ಮೂಲನಾ ಕಾರ್ಯಕ್ರಮದಡಿ ಉಚಿತ ಚಿಕಿತ್ಸೆಯನ್ನು ಆರಂಭಿಸಿ ಪೂರ್ಣಗೊಳಿಸಬೇಕು.",
             "ml": "നിങ്ങളുടെ കഫത്തിൽ ക്ഷയരോഗാണുക്കളെ കണ്ടെത്തി; ദേശീയ ക്ഷയരോഗ നിർമാർജന പദ്ധതി പ്രകാരം സൗജന്യ ചികിത്സ ആരംഭിച്ച് പൂർത്തിയാക്കണം.",
         }),
    _lab("lab_osteopenia", "Osteopenia / Osteoporosis", ["low bone mineral density", "BMD T-score low", "weak bones"],
         "opd_orthopedics", "routine", {
             "en": "Your bones are thinner than normal, which raises the risk of fractures; calcium, vitamin D, exercise and medicines can help.",
             "hi": "आपकी हड्डियां सामान्य से पतली हैं, जिससे फ्रैक्चर का खतरा बढ़ता है; कैल्शियम, विटामिन डी, व्यायाम और दवाएं मदद कर सकती हैं।",
             "mr": "तुमची हाडे सामान्यपेक्षा पातळ आहेत, ज्यामुळे हाड मोडण्याचा धोका वाढतो; कॅल्शियम, व्हिटॅमिन डी, व्यायाम व औषधे मदत करू शकतात.",
             "ta": "உங்கள் எலும்புகள் இயல்பை விட மெலிதாக உள்ளன; இதனால் எலும்பு முறிவு அபாயம் அதிகம்; கால்சியம், வைட்டமின் டி, உடற்பயிற்சி, மருந்துகள் உதவும்.",
             "bn": "আপনার হাড় স্বাভাবিকের চেয়ে পাতলা, যাতে হাড় ভাঙার ঝুঁকি বাড়ে; ক্যালসিয়াম, ভিটামিন ডি, ব্যায়াম ও ওষুধ সাহায্য করতে পারে।",
             "te": "మీ ఎముకలు సాధారణం కంటే పలుచగా ఉన్నాయి; దీనివల్ల ఎముకలు విరిగే ప్రమాదం పెరుగుతుంది; కాల్షియం, విటమిన్ డి, వ్యాయామం, మందులు సహాయపడతాయి.",
             "gu": "તમારાં હાડકાં સામાન્ય કરતાં પાતળાં છે, જેનાથી ફ્રેક્ચરનું જોખમ વધે છે; કેલ્શિયમ, વિટામિન ડી, કસરત અને દવાઓ મદદ કરી શકે છે.",
             "kn": "ನಿಮ್ಮ ಮೂಳೆಗಳು ಸಾಮಾನ್ಯಕ್ಕಿಂತ ತೆಳುವಾಗಿವೆ; ಇದರಿಂದ ಮುರಿತದ ಅಪಾಯ ಹೆಚ್ಚುತ್ತದೆ; ಕ್ಯಾಲ್ಸಿಯಂ, ವಿಟಮಿನ್ ಡಿ, ವ್ಯಾಯಾಮ ಮತ್ತು ಔಷಧಿಗಳು ಸಹಾಯ ಮಾಡುತ್ತವೆ.",
             "ml": "നിങ്ങളുടെ എല്ലുകൾ സാധാരണയേക്കാൾ നേർത്തതാണ്; ഇത് ഒടിവിനുള്ള സാധ്യത കൂട്ടുന്നു; കാൽസ്യം, വിറ്റാമിൻ ഡി, വ്യായാമം, മരുന്നുകൾ എന്നിവ സഹായിക്കും.",
         }),
    _lab("lab_psa_high", "Raised PSA", ["high prostate specific antigen", "PSA elevated"],
         "opd_urology", "soon", {
             "en": "PSA, a prostate marker, is raised; it can be due to prostate enlargement, infection or, less often, cancer, so a urologist should review it.",
             "hi": "प्रोस्टेट का मार्कर पीएसए बढ़ा हुआ है; यह प्रोस्टेट बढ़ने, संक्रमण या कभी-कभी कैंसर के कारण हो सकता है, इसलिए यूरोलॉजिस्ट को दिखाएं।",
             "mr": "प्रोस्टेटचा मार्कर पीएसए वाढला आहे; हे प्रोस्टेट वाढ, संसर्ग किंवा क्वचित कर्करोगामुळे असू शकते, म्हणून युरोलॉजिस्टला दाखवा.",
             "ta": "புரோஸ்டேட் குறியீடான PSA அதிகரித்துள்ளது; இது புரோஸ்டேட் வீக்கம், தொற்று அல்லது அரிதாக புற்றுநோயால் இருக்கலாம்; சிறுநீரக அறுவை நிபுணரிடம் காட்டவும்.",
             "bn": "প্রোস্টেটের মার্কার PSA বেড়েছে; এটি প্রোস্টেট বড় হওয়া, সংক্রমণ বা কম ক্ষেত্রে ক্যান্সারের কারণে হতে পারে, তাই ইউরোলজিস্ট দেখান।",
             "te": "ప్రోస్టేట్ సూచిక అయిన PSA పెరిగింది; ఇది ప్రోస్టేట్ పెరుగుదల, ఇన్ఫెక్షన్ లేదా అరుదుగా క్యాన్సర్ వల్ల కావచ్చు, కాబట్టి యూరాలజిస్ట్‌ను సంప్రదించండి.",
             "gu": "પ્રોસ્ટેટનો માર્કર PSA વધેલો છે; તે પ્રોસ્ટેટ વધવા, ચેપ અથવા ક્યારેક કેન્સરને કારણે હોઈ શકે છે, તેથી યુરોલોજિસ્ટને બતાવો.",
             "kn": "ಪ್ರಾಸ್ಟೇಟ್ ಸೂಚಕ PSA ಹೆಚ್ಚಾಗಿದೆ; ಇದು ಪ್ರಾಸ್ಟೇಟ್ ಹಿಗ್ಗುವಿಕೆ, ಸೋಂಕು ಅಥವಾ ಅಪರೂಪವಾಗಿ ಕ್ಯಾನ್ಸರ್‌ನಿಂದ ಆಗಿರಬಹುದು, ಆದ್ದರಿಂದ ಯೂರಾಲಜಿಸ್ಟ್‌ಗೆ ತೋರಿಸಿ.",
             "ml": "പ്രോസ്റ്റേറ്റ് സൂചകമായ PSA കൂടിയിട്ടുണ്ട്; ഇത് പ്രോസ്റ്റേറ്റ് വീക്കം, അണുബാധ അല്ലെങ്കിൽ അപൂർവമായി കാൻസർ മൂലമാകാം, അതിനാൽ യൂറോളജിസ്റ്റിനെ കാണുക.",
         }),
    _lab("lab_cervical_spondylosis", "Cervical Spondylosis on X-ray", ["degenerative changes cervical spine", "osteophytes neck", "neck spondylosis"],
         "opd_orthopedics", "routine", {
             "en": "The X-ray shows age-related wear in the neck bones, which can cause neck pain or arm tingling; posture and exercises usually help.",
             "hi": "एक्स-रे में गर्दन की हड्डियों में उम्र से जुड़ी घिसावट दिख रही है, जिससे गर्दन दर्द या हाथ में झुनझुनी हो सकती है; सही मुद्रा और व्यायाम से आमतौर पर आराम मिलता है।",
             "mr": "एक्स-रेमध्ये मानेच्या हाडांची वयानुसार झीज दिसते, ज्यामुळे मानदुखी किंवा हाताला मुंग्या येऊ शकतात; योग्य बसण्याची पद्धत व व्यायामाने सहसा आराम मिळतो.",
             "ta": "எக்ஸ்-ரேயில் கழுத்து எலும்புகளில் வயது சார்ந்த தேய்மானம் தெரிகிறது; இதனால் கழுத்து வலி அல்லது கை மரத்துப்போதல் ஏற்படலாம்; சரியான தோரணையும் பயிற்சிகளும் உதவும்.",
             "bn": "এক্স-রেতে ঘাড়ের হাড়ে বয়সজনিত ক্ষয় দেখা যাচ্ছে, যাতে ঘাড়ে ব্যথা বা হাতে ঝিনঝিন হতে পারে; সঠিক ভঙ্গি ও ব্যায়ামে সাধারণত উপকার হয়।",
             "te": "ఎక్స్-రేలో మెడ ఎముకల్లో వయసు సంబంధిత అరుగుదల కనిపిస్తోంది; దీనివల్ల మెడ నొప్పి లేదా చేతి తిమ్మిర్లు రావచ్చు; సరైన భంగిమ, వ్యాయామాలు సాధారణంగా ఉపశమనం ఇస్తాయి.",
             "gu": "એક્સ-રેમાં ગરદનના હાડકામાં ઉંમર સંબંધિત ઘસારો દેખાય છે, જેનાથી ગરદનનો દુખાવો કે હાથમાં ઝણઝણાટી થઈ શકે છે; યોગ્ય મુદ્રા અને કસરતથી સામાન્ય રીતે રાહત મળે છે.",
             "kn": "ಎಕ್ಸ್-ರೇಯಲ್ಲಿ ಕುತ್ತಿಗೆಯ ಮೂಳೆಗಳಲ್ಲಿ ವಯಸ್ಸಿಗೆ ಸಂಬಂಧಿಸಿದ ಸವೆತ ಕಾಣುತ್ತಿದೆ; ಇದರಿಂದ ಕುತ್ತಿಗೆ ನೋವು ಅಥವಾ ಕೈ ಜುಮ್ಮೆನಿಸುವಿಕೆ ಆಗಬಹುದು; ಸರಿಯಾದ ಭಂಗಿ ಮತ್ತು ವ್ಯಾಯಾಮ ಸಹಾಯ ಮಾಡುತ್ತವೆ.",
             "ml": "എക്സ്-റേയിൽ കഴുത്തിലെ എല്ലുകളിൽ പ്രായസംബന്ധമായ തേയ്മാനം കാണുന്നു; ഇത് കഴുത്തുവേദനയോ കൈയിൽ തരിപ്പോ ഉണ്ടാക്കാം; ശരിയായ ഇരിപ്പും വ്യായാമവും സാധാരണയായി സഹായിക്കും.",
         }),
]

# ---------------------------------------------------------------------------
# 5. EVAL BENCHMARK — 50 cross-lingual patient queries with ground truth
# ---------------------------------------------------------------------------
# Languages: Hindi (9), Tamil (8), Marathi (8), Bengali (8), Telugu (8), Hinglish (9)


def _q(qid, lang, query, opd_id, condition_id):
    return {"id": qid, "lang": lang, "query": query, "opd_id": opd_id, "condition_id": condition_id}


EVAL_BENCHMARK = [
    # Hindi
    _q("hi_01", "hi", "मुझे तीन दिन से तेज़ बुखार है, बदन में बहुत दर्द है और आँखों के पीछे दर्द होता है", "opd_general_medicine", "cond_dengue"),
    _q("hi_02", "hi", "दो हफ्ते से ज़्यादा खांसी है, रात को पसीना आता है और वज़न घट रहा है", "opd_pulmonology", "cond_tuberculosis"),
    _q("hi_03", "hi", "खाना खाने के बाद सीने में जलन और खट्टी डकार आती है", "opd_gastroenterology", "cond_gerd"),
    _q("hi_04", "hi", "मेरे घुटनों में दर्द रहता है, सीढ़ियां चढ़ने में बहुत तकलीफ होती है", "opd_orthopedics", "cond_knee_osteoarthritis"),
    _q("hi_05", "hi", "कमर के एक तरफ से तेज़ दर्द उठकर नीचे की ओर जाता है, पेशाब में खून भी आया", "opd_urology", "cond_kidney_stone"),
    _q("hi_06", "hi", "बहुत प्यास लगती है, रात में बार-बार पेशाब जाना पड़ता है और वज़न कम हो रहा है", "opd_endocrinology", "cond_type2_diabetes"),
    _q("hi_07", "hi", "दादी को धुंधला दिखता है, आँख की पुतली में सफेदी सी दिखती है", "opd_ophthalmology", "cond_cataract"),
    _q("hi_08", "hi", "बहुत उदास रहता हूँ, किसी काम में मन नहीं लगता, नींद नहीं आती", "opd_psychiatry", "cond_depression"),
    _q("hi_09", "hi", "शरीर पर गोल लाल चकत्ते हैं जिनमें बहुत खुजली होती है", "opd_dermatology", "cond_ringworm"),
    # Tamil
    _q("ta_01", "ta", "எனக்கு கடுமையான தலைவலி, ஒரு பக்கம் மட்டும், வெளிச்சம் பார்த்தால் வாந்தி வருகிறது", "opd_neurology", "cond_migraine"),
    _q("ta_02", "ta", "குழந்தைக்கு இரண்டு நாளாக வயிற்றுப்போக்கு, தண்ணீர் போல் போகிறது", "opd_pediatrics", "cond_child_diarrhoea"),
    _q("ta_03", "ta", "காதில் வலி, காதிலிருந்து சீழ் வருகிறது, சரியாக கேட்கவில்லை", "opd_ent", "cond_ear_infection"),
    _q("ta_04", "ta", "பல் வலி, குளிர்ந்த தண்ணீர் குடித்தால் கூச்சம், இரவில் வலி அதிகம்", "opd_dental", "cond_dental_caries"),
    _q("ta_05", "ta", "நடக்கும்போது நெஞ்சில் அழுத்தம், ஓய்வெடுத்தால் சரியாகிவிடுகிறது", "opd_cardiology", "cond_angina"),
    _q("ta_06", "ta", "மாதவிடாய் ஒழுங்காக வரவில்லை, முகத்தில் முடி வளர்கிறது, எடை கூடுகிறது", "opd_obgyn", "cond_pcos"),
    _q("ta_07", "ta", "இரவில் மூச்சுத்திணறல், நெஞ்சில் இழுப்பு சத்தம், தூசியில் அதிகமாகிறது", "opd_pulmonology", "cond_asthma"),
    _q("ta_08", "ta", "எப்போதும் சோர்வாக இருக்கிறது, உடல் வெளுத்துப் போயிருக்கிறது, நடந்தால் மூச்சு வாங்குகிறது", "opd_general_medicine", "cond_anaemia"),
    # Marathi
    _q("mr_01", "mr", "डोळे लाल झाले आहेत, डोळ्यांतून पाणी आणि चिकट घाण येते", "opd_ophthalmology", "cond_conjunctivitis"),
    _q("mr_02", "mr", "कंबर खूप दुखते, जड वजन उचलल्यानंतर सुरू झाले", "opd_orthopedics", "cond_low_back_pain"),
    _q("mr_03", "mr", "अंगावर खूप खाज येते, रात्री जास्त, घरातील सगळ्यांना होते", "opd_dermatology", "cond_scabies"),
    _q("mr_04", "mr", "डोळे आणि लघवी पिवळी झाली आहे, भूक लागत नाही, मळमळ होते", "opd_gastroenterology", "cond_jaundice_hepatitis"),
    _q("mr_05", "mr", "सकाळी चेहरा सुजलेला असतो, पाय सुजले आहेत, लघवी फेसाळ होते", "opd_nephrology", "cond_nephrotic"),
    _q("mr_06", "mr", "सतत थकवा, थंडी जास्त वाजते, वजन वाढले, केस गळतात", "opd_endocrinology", "cond_hypothyroidism"),
    _q("mr_07", "mr", "दहा दिवसांपासून ताप आहे, रोज वाढतो, पोटात दुखते, भूक नाही", "opd_general_medicine", "cond_typhoid"),
    _q("mr_08", "mr", "खांदा आखडला आहे, हात डोक्यावर करता येत नाही", "opd_physiotherapy", "cond_frozen_shoulder"),
    # Bengali
    _q("bn_01", "bn", "আমার রক্তচাপ বেশি, মাথা ভার লাগে, ঘাড়ে ব্যথা", "opd_cardiology", "cond_hypertension"),
    _q("bn_02", "bn", "সারাক্ষণ দুশ্চিন্তা হয়, বুক ধড়ফড় করে, হাত কাঁপে", "opd_psychiatry", "cond_anxiety"),
    _q("bn_03", "bn", "বাবার প্রস্রাব খুব ধীরে হয়, রাতে বারবার উঠতে হয়", "opd_urology", "cond_bph"),
    _q("bn_04", "bn", "মুখে একটা ঘা তিন সপ্তাহেও সারছে না, আমি গুটখা খাই", "opd_oncology", "cond_oral_cancer_warning"),
    _q("bn_05", "bn", "স্তনে একটা শক্ত চাকা অনুভব করছি, ব্যথা নেই", "opd_oncology", "cond_breast_lump"),
    _q("bn_06", "bn", "গলা ব্যথা, ঢোক গিলতে কষ্ট, জ্বর, টনসিল ফুলে গেছে", "opd_ent", "cond_tonsillitis"),
    _q("bn_07", "bn", "দাঁত মাজার সময় মাড়ি থেকে রক্ত পড়ে, মুখে দুর্গন্ধ", "opd_dental", "cond_gum_disease"),
    _q("bn_08", "bn", "সাদা স্রাব হচ্ছে, দুর্গন্ধ আর চুলকানি আছে", "opd_obgyn", "cond_white_discharge"),
    # Telugu
    _q("te_01", "te", "గతంలో ఫిట్స్ వచ్చాయి, మందులు ఆపేశాను, మళ్ళీ మూర్ఛ వస్తుందేమో భయం", "opd_neurology", "cond_epilepsy"),
    _q("te_02", "te", "బాబుకి జలుబు, దగ్గు, కొంచెం జ్వరం ఉంది", "opd_pediatrics", "cond_child_ari"),
    _q("te_03", "te", "మధుమేహం ఉంది, కాళ్ల వాపు, మూత్రం తగ్గింది, క్రియాటినిన్ ఎక్కువ అన్నారు", "opd_nephrology", "cond_ckd"),
    _q("te_04", "te", "తిన్న తర్వాత కడుపులో మంట, పుల్లని త్రేనుపులు వస్తున్నాయి", "opd_gastroenterology", "cond_gerd"),
    _q("te_05", "te", "రెండు వారాలుగా దగ్గు, కఫంలో రక్తం, సాయంత్రం జ్వరం", "opd_pulmonology", "cond_tuberculosis"),
    _q("te_06", "te", "తీవ్ర జ్వరం, ఒళ్ళు నొప్పులు, కళ్ల వెనుక నొప్పి, దద్దుర్లు", "opd_general_medicine", "cond_dengue"),
    _q("te_07", "te", "మోకాలి నొప్పి, మెట్లు ఎక్కలేకపోతున్నాను, వయసు 60", "opd_orthopedics", "cond_knee_osteoarthritis"),
    _q("te_08", "te", "ఎప్పుడూ దిగులుగా ఉంటుంది, ఏ పనీ చేయాలనిపించదు, నిద్ర పట్టదు", "opd_psychiatry", "cond_depression"),
    # Hinglish
    _q("hg_01", "hinglish", "mujhe 3 din se tez bukhar hai aur badan mein bahut dard hai, platelets kam aaye", "opd_general_medicine", "cond_dengue"),
    _q("hg_02", "hinglish", "khana khane ke baad pet mein jalan aur khatte dakar aate hain", "opd_gastroenterology", "cond_gerd"),
    _q("hg_03", "hinglish", "sugar badha hua hai, bahut pyaas lagti hai aur baar baar peshab", "opd_endocrinology", "cond_type2_diabetes"),
    _q("hg_04", "hinglish", "daant mein keeda laga hai, raat ko bahut dard hota hai", "opd_dental", "cond_dental_caries"),
    _q("hg_05", "hinglish", "aankh laal hai aur chipchipa paani aa raha hai, subah aankh chipak jaati hai", "opd_ophthalmology", "cond_conjunctivitis"),
    _q("hg_06", "hinglish", "kamar ke side mein bahut tez dard jo neeche jaata hai, peshab mein jalan", "opd_urology", "cond_kidney_stone"),
    _q("hg_07", "hinglish", "baby ko 2 din se loose motion ho rahe hain, 1 saal ka hai", "opd_pediatrics", "cond_child_diarrhoea"),
    _q("hg_08", "hinglish", "BP high rehta hai, sir bhaari lagta hai, gardan mein dard", "opd_cardiology", "cond_hypertension"),
    _q("hg_09", "hinglish", "kaan mein dard aur kam sunai de raha hai, kaan beh raha hai", "opd_ent", "cond_ear_infection"),
]

# ---------------------------------------------------------------------------
# 6. ONE-CLICK SAMPLE PILLS (pre-embedded by build_index.py for offline use)
# ---------------------------------------------------------------------------

SAMPLE_SYMPTOM_QUERIES = [
    {"lang": "हिन्दी", "label": "सीने में तेज़ दर्द (आपातकाल)", "query": "सीने में तेज़ दर्द है जो बाएं हाथ तक जा रहा है, बहुत पसीना आ रहा है"},
    {"lang": "हिन्दी", "label": "तेज़ बुखार, बदन दर्द", "query": "मुझे तीन दिन से तेज़ बुखार है, बदन में बहुत दर्द है और आँखों के पीछे दर्द होता है"},
    {"lang": "தமிழ்", "label": "ஒற்றைத் தலைவலி", "query": "எனக்கு கடுமையான தலைவலி, ஒரு பக்கம் மட்டும், வெளிச்சம் பார்த்தால் வாந்தி வருகிறது"},
    {"lang": "தமிழ்", "label": "குழந்தை வயிற்றுப்போக்கு", "query": "குழந்தைக்கு இரண்டு நாளாக வயிற்றுப்போக்கு, தண்ணீர் போல் போகிறது"},
    {"lang": "मराठी", "label": "कावीळ", "query": "डोळे आणि लघवी पिवळी झाली आहे, भूक लागत नाही, मळमळ होते"},
    {"lang": "मराठी", "label": "खांदा आखडला", "query": "खांदा आखडला आहे, हात डोक्यावर करता येत नाही"},
    {"lang": "বাংলা", "label": "উচ্চ রক্তচাপ", "query": "আমার রক্তচাপ বেশি, মাথা ভার লাগে, ঘাড়ে ব্যথা"},
    {"lang": "বাংলা", "label": "স্তনে চাকা", "query": "স্তনে একটা শক্ত চাকা অনুভব করছি, ব্যথা নেই"},
    {"lang": "తెలుగు", "label": "దగ్గు, కఫంలో రక్తం", "query": "రెండు వారాలుగా దగ్గు, కఫంలో రక్తం, సాయంత్రం జ్వరం"},
    {"lang": "తెలుగు", "label": "మోకాలి నొప్పి", "query": "మోకాలి నొప్పి, మెట్లు ఎక్కలేకపోతున్నాను, వయసు 60"},
    {"lang": "Hinglish", "label": "seene mein tez dard (emergency)", "query": "seene mein tez dard ho raha hai jo baayein haath tak ja raha hai, bahut pasina aa raha hai"},
    {"lang": "Hinglish", "label": "acidity, khatte dakar", "query": "khana khane ke baad pet mein jalan aur khatte dakar aate hain"},
    {"lang": "Hinglish", "label": "baby loose motion", "query": "baby ko 2 din se loose motion ho rahe hain, 1 saal ka hai"},
    {"lang": "Hinglish", "label": "vague: thoda theek nahi", "query": "bas thoda sa theek nahi lag raha"},
]

SAMPLE_LAB_QUERIES = [
    "Elevated HbA1c",
    "Microcytic Hypochromic Anaemia",
    "Elevated Serum Creatinine",
    "Grade 1 Fatty Liver",
    "Thrombocytopenia",
    "Raised TSH",
    "Hyperuricemia",
    "MTB Detected on Sputum NAAT",
]


# ---------------------------------------------------------------------------
# Document text builders (what build_index.py embeds — WITHOUT instruction)
# ---------------------------------------------------------------------------

def red_flag_doc(rf: dict) -> str:
    return f"{rf['title_en']} / {rf['title_hi']}. {rf['text']}"


def red_flag_chunks(rf: dict) -> list:
    """Short single-language chunks of one red flag: [(chunk_id, text)].

    The original document mixes 6 scripts in one string, which dilutes a short
    emergency query (semantic recall was 46% at 0.76). Each sentence of the
    multilingual description becomes its own chunk, plus one chunk of the
    keyword phrases. A red flag scores as its best-matching chunk.
    """
    parts = [x.strip() for x in re.split(r"(?<=[.।])\s+", rf["text"]) if len(x.strip()) > 3]
    texts = [f"{rf['title_en']}: {parts[0]}"] if parts else [rf["title_en"]]
    texts += [f"{rf['title_hi']}: {x}" if i == 0 and not x.isascii() else x for i, x in enumerate(parts[1:])]
    texts.append(", ".join(dict.fromkeys(rf["keywords"])))
    return [(f"{rf['id']}::{i}", t) for i, t in enumerate(texts)]


OPD_CHUNK_LANGS = ("en", "hi", "mr", "ta", "bn", "te", "colloquial")


def opd_doc(opd: dict) -> str:
    """One-string summary of an OPD (exported for audit; retrieval uses opd_chunks)."""
    d = opd["descriptors"]
    return (
        f"Hospital OPD department: {opd['names']['en']} / {opd['names']['hi']}. "
        f"Symptoms: {opd['symptoms_en']}. "
        + " | ".join(d[k] for k in ("hi", "mr", "ta", "bn", "te", "hinglish"))
    )


def opd_chunks(opd: dict) -> list:
    """Short, single-language chunks of one OPD document: [(chunk_id, text)].

    A long mixed-language document dilutes a short colloquial query (every OPD
    scored ~0.6 for "2 din se loose motion ho rahe hain"). Scoring an OPD by its
    best-matching chunk keeps each language's signal sharp.
    """
    d, n = opd["descriptors"], opd["names"]
    phrases = [x.strip() for x in d["hinglish"].split(",")] + OPD_COLLOQUIAL.get(opd["id"], [])
    colloquial = ", ".join(dict.fromkeys(phrases))
    texts = {
        "en": f"Hospital OPD department: {n['en']}. Symptoms: {opd['symptoms_en']}",
        "hi": f"{n['hi']}: {d['hi']}",
        "mr": f"{n['mr']}: {d['mr']}",
        "ta": f"{n['ta']}: {d['ta']}",
        "bn": f"{n['bn']}: {d['bn']}",
        "te": f"{n['te']}: {d['te']}",
        "colloquial": f"{n['en']} OPD: {colloquial}",
    }
    return [(f"{opd['id']}::{k}", texts[k]) for k in OPD_CHUNK_LANGS]


CONDITION_COLLOQUIAL = {
    "cond_acute_gastroenteritis": "loose motion, dast, julab, pet kharab, baar baar toilet, ulti aur dast, pet me marod",
    "cond_child_diarrhoea": "baby ko loose motion, bachche ko dast, bachcha ulti kar raha",
    "cond_gerd": "acidity, khatte dakar, seene me jalan, gas",
    "cond_uti": "peshab me jalan, baar baar peshab, urine infection",
    "cond_viral_fever": "bukhar, sardi zukam, naak beh rahi, gala kharab, badan dard",
    "cond_cervical_spondylosis": "gardan me dard, gardan akad gayi, haath me jhunjhuni",
    "cond_migraine": "aadha sir dard, ek taraf sir dard, roshni se dikkat",
    "cond_tuberculosis": "lambi khansi, balgam me khoon, raat ko pasina",
}


def condition_doc(c: dict) -> str:
    extra = CONDITION_COLLOQUIAL.get(c["id"])
    return (
        f"{c['name_en']} / {c['name_hi']}. Symptoms: {c['symptoms_en']}. {c['symptoms_hi']}."
        + (f" Common words: {extra}." if extra else "")
    )


def lab_doc(lab: dict) -> str:
    return f"{lab['term']} ({', '.join(lab['synonyms'])}). {lab['explain']['en']}"


def opd_by_id() -> dict:
    return {o["id"]: o for o in OPD_DEPARTMENTS}


def condition_by_id() -> dict:
    return {c["id"]: c for c in CLINICAL_CONDITIONS}


def lab_by_id() -> dict:
    return {lab["id"]: lab for lab in LAB_TERMS}


def _self_check() -> None:
    assert len(RED_FLAGS) == 12
    assert len(OPD_DEPARTMENTS) == 18
    assert len(CLINICAL_CONDITIONS) == 40
    assert len(LAB_TERMS) == 36
    assert len(EVAL_BENCHMARK) == 50
    opds, conds = opd_by_id(), condition_by_id()
    for c in CLINICAL_CONDITIONS:
        assert c["opd_id"] in opds, c["id"]
    for lab in LAB_TERMS:
        assert lab["opd_id"] in opds, lab["id"]
        assert set(lab["explain"]) == set(LAB_LANGUAGES), lab["id"]
    for q in EVAL_BENCHMARK:
        assert q["opd_id"] in opds and q["condition_id"] in conds, q["id"]
        assert conds[q["condition_id"]]["opd_id"] == q["opd_id"], q["id"]
    for o in OPD_DEPARTMENTS:
        assert set(o["names"]) == set(LAB_LANGUAGES), o["id"]


_self_check()


# ---------------------------------------------------------------------------
# 7. EXTRA EVALUATION SPLITS (embedded by build_index.py, reported separately)
# ---------------------------------------------------------------------------
# Messy held-out split: typos, mixed script, SMS-style Hinglish, and vague
# complaints. Not used to design thresholds; reported on its own.
# ``expect_abstain=True`` marks vague queries where the safe behaviour is to
# abstain (General Medicine), so they are scored on abstention, not rank.

def _m(qid, query, opd_id, condition_id=None, expect_abstain=False):
    return {"id": qid, "lang": "messy", "query": query, "opd_id": opd_id,
            "condition_id": condition_id, "expect_abstain": expect_abstain}


MESSY_HELDOUT = [
    _m("mx_01", "sir dard bahut jyada hai ek taraf, roshni se problem hoti h", "opd_neurology", "cond_migraine"),
    _m("mx_02", "sugr bdh gya h, pyas bht lgti h", "opd_endocrinology", "cond_type2_diabetes"),
    _m("mx_03", "आंख में कचरा जैसा लगता है aur laal ho gayi hai", "opd_ophthalmology", "cond_conjunctivitis"),
    _m("mx_04", "ghutno me dard, sidhi chadne me taklif", "opd_orthopedics", "cond_knee_osteoarthritis"),
    _m("mx_05", "khasi 3 hafte se, balgam me khoon aya", "opd_pulmonology", "cond_tuberculosis"),
    _m("mx_06", "बच्चे को loose motion और ulti", "opd_pediatrics", "cond_child_diarrhoea"),
    _m("mx_07", "periods time pe nahi aate, chehre pe baal", "opd_obgyn", "cond_pcos"),
    _m("mx_08", "daat me thanda lagta h, keeda", "opd_dental", "cond_dental_caries"),
    _m("mx_09", "peshab me jalan, kamar ke side me dard, pathri?", "opd_urology", "cond_kidney_stone"),
    _m("mx_10", "kaan se peep aa raha, sunai kam", "opd_ent", "cond_ear_infection"),
    _m("mx_11", "kuch theek nahi lag raha yaar", "opd_general_medicine", expect_abstain=True),
    _m("mx_12", "body weird feel ho rahi hai", "opd_general_medicine", expect_abstain=True),
    _m("mx_13", "mujhe ajeeb sa lagta hai kabhi kabhi", "opd_general_medicine", expect_abstain=True),
    # v5: colloquial adult complaints, added after "2 din se loose motion ho rahe hain" was mis-routed.
    # Note: written after the failure was seen, so treat them as a regression set, not a blind test.
    _m("mx_14", "2 din se loose motion ho rahe hain", "opd_gastroenterology", "cond_acute_gastroenteritis"),
    _m("mx_15", "subah se pet kharab hai, baar baar toilet jaana pad raha", "opd_gastroenterology",
       "cond_acute_gastroenteritis"),
    _m("mx_16", "kal se julab lagle aahet ani ulti hote", "opd_gastroenterology", "cond_acute_gastroenteritis"),
    _m("mx_17", "peshab karte waqt jalan hoti hai, baar baar jana padta hai", "opd_urology", "cond_uti"),
    _m("mx_18", "sardi zukam aur halka bukhar 2 din se", "opd_general_medicine", "cond_viral_fever"),
    _m("mx_19", "gardan akad gayi hai, haath me jhunjhuni", "opd_physiotherapy", "cond_cervical_spondylosis"),
    _m("mx_20", "dast aur ulti dono ho rahe hain kal raat se", "opd_gastroenterology", "cond_acute_gastroenteritis"),
]

# Real-user split: ADD YOUR OWN COLLECTED QUERIES HERE (verbatim, in the
# person's own words / script). Then re-run build_index.py and evaluate.py.
# Fields: id, lang (any label, e.g. "hi", "hinglish", "mr"), query, opd_id,
# condition_id (or None), expect_abstain (True only for genuinely vague ones).
# Example:
#   {"id": "ru_01", "lang": "hinglish", "query": "pet mein marod ho raha hai subah se",
#    "opd_id": "opd_gastroenterology", "condition_id": None, "expect_abstain": False},
REAL_USER_QUERIES: list = []

# Emergency positives for red-flag threshold calibration (semantic score only)
RED_FLAG_TESTS = [
    {"id": "rt_01", "red_flag": "rf_heart_attack", "query": "mere papa ko seene mein bahut dard ho raha hai, pasina aa raha hai aur saans phool rahi hai"},
    {"id": "rt_02", "red_flag": "rf_stroke", "query": "அம்மாவுக்கு திடீரென்று முகம் ஒரு பக்கம் கோணிவிட்டது, பேச முடியவில்லை"},
    {"id": "rt_03", "red_flag": "rf_snakebite_poison", "query": "बच्चे ने कीटनाशक पी लिया है"},
    {"id": "rt_04", "red_flag": "rf_snakebite_poison", "query": "সাপে কামড়েছে, পা ফুলে যাচ্ছে"},
    {"id": "rt_05", "red_flag": "rf_unconscious_seizure", "query": "ఆమె స్పృహ కోల్పోయింది, లేవడం లేదు"},
    {"id": "rt_06", "red_flag": "rf_pregnancy_danger", "query": "गरोदर आहे आणि खूप रक्तस्राव होत आहे"},
    {"id": "rt_07", "red_flag": "rf_bleeding", "query": "khoon ki ulti ho rahi hai aur kala potty"},
    {"id": "rt_08", "red_flag": "rf_head_injury_trauma", "query": "accident hua, sir pe chot lagi, ulti ho rahi hai"},
    {"id": "rt_09", "red_flag": "rf_self_harm", "query": "jeene ka mann nahi karta, khud ko khatam karna chahta hoon"},
    {"id": "rt_10", "red_flag": "rf_anaphylaxis", "query": "injection ke baad gala aur hont sooj gaye, saans nahi aa rahi"},
    {"id": "rt_11", "red_flag": "rf_dengue_warning", "query": "बुखार के साथ मसूड़ों से खून और पेट में तेज़ दर्द"},
    {"id": "rt_12", "red_flag": "rf_child_danger", "query": "बच्चा बिल्कुल सुस्त है, दूध नहीं पी रहा, सांस बहुत तेज़"},
    {"id": "rt_13", "red_flag": "rf_breathing", "query": "saans bilkul nahi aa rahi, hont neele pad gaye"},
]

# Same symptom written in 7 languages: used for the cross-lingual PCA map
CROSS_LINGUAL_SETS = [
    {"concept": "Acidity after meals", "condition_id": "cond_gerd", "texts": {
        "en": "Burning in my chest after eating and sour burps",
        "hi": "खाना खाने के बाद सीने में जलन और खट्टी डकार",
        "mr": "जेवणानंतर छातीत जळजळ आणि आंबट ढेकर",
        "ta": "சாப்பிட்ட பிறகு நெஞ்செரிச்சல் மற்றும் புளிப்பு ஏப்பம்",
        "bn": "খাওয়ার পর বুক জ্বালা আর টক ঢেকুর",
        "te": "తిన్న తర్వాత ఛాతీలో మంట, పుల్లని త్రేనుపులు",
        "hinglish": "khane ke baad seene mein jalan aur khatti dakar"}},
    {"concept": "Fever with body ache", "condition_id": "cond_dengue", "texts": {
        "en": "High fever for three days with severe body ache",
        "hi": "तीन दिन से तेज़ बुखार और बदन में बहुत दर्द",
        "mr": "तीन दिवसांपासून खूप ताप आणि अंगदुखी",
        "ta": "மூன்று நாட்களாக கடுமையான காய்ச்சல், உடல் வலி",
        "bn": "তিন দিন ধরে খুব জ্বর আর গা ব্যথা",
        "te": "మూడు రోజులుగా తీవ్ర జ్వరం, ఒళ్ళు నొప్పులు",
        "hinglish": "teen din se tez bukhar aur badan mein bahut dard"}},
    {"concept": "Cough with blood", "condition_id": "cond_tuberculosis", "texts": {
        "en": "Cough for two weeks with blood in the sputum",
        "hi": "दो हफ्ते से खांसी और बलगम में खून",
        "mr": "दोन आठवड्यांपासून खोकला आणि बेडक्यात रक्त",
        "ta": "இரண்டு வாரமாக இருமல், சளியில் இரத்தம்",
        "bn": "দুই সপ্তাহ ধরে কাশি, কফে রক্ত",
        "te": "రెండు వారాలుగా దగ్గు, కఫంలో రక్తం",
        "hinglish": "do hafte se khansi aur balgam mein khoon"}},
    {"concept": "Knee pain on stairs", "condition_id": "cond_knee_osteoarthritis", "texts": {
        "en": "Knee pain when climbing stairs",
        "hi": "सीढ़ियां चढ़ते समय घुटनों में दर्द",
        "mr": "जिना चढताना गुडघेदुखी",
        "ta": "படி ஏறும்போது முழங்கால் வலி",
        "bn": "সিঁড়ি ভাঙার সময় হাঁটুতে ব্যথা",
        "te": "మెట్లు ఎక్కేటప్పుడు మోకాలి నొప్పి",
        "hinglish": "seedhi chadhte waqt ghutne mein dard"}},
]

CROSS_LINGUAL_LANGS = {"en": "English", "hi": "Hindi", "mr": "Marathi", "ta": "Tamil", "bn": "Bengali",
                       "te": "Telugu", "hinglish": "Hinglish"}


def _self_check_extra() -> None:
    opds, conds = opd_by_id(), condition_by_id()
    rf_ids = {r["id"] for r in RED_FLAGS}
    for q in MESSY_HELDOUT + list(REAL_USER_QUERIES):
        assert q["opd_id"] in opds, q["id"]
        assert q.get("condition_id") is None or q["condition_id"] in conds, q["id"]
    for t in RED_FLAG_TESTS:
        assert t["red_flag"] in rf_ids, t["id"]
    for c in CROSS_LINGUAL_SETS:
        assert c["condition_id"] in conds and set(c["texts"]) == set(CROSS_LINGUAL_LANGS), c["concept"]


_self_check_extra()
