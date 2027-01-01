import io
import re
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent


def find_weights() -> Path:
    candidates = [
        BASE_DIR / "weights" / "best.pt",
        BASE_DIR / "best.pt",
        Path.home() / "Downloads" / "best.pt",
        Path.home() / "Downloads" / "backend" / "best.pt",
        Path.home() / "Downloads" / "backend" / "weights" / "best.pt",
        Path.home() / "Desktop" / "best.pt",
    ]
    for p in candidates:
        if p.exists() and p.is_file():
            return p
    matches = list(Path.home().rglob("best.pt"))
    if matches:
        return matches[0]
    raise FileNotFoundError("لم يتم العثور على ملف الأوزان best.pt.")


FALLBACK_GUIDE = {
    "apple": {
        "ar_name": "تفاح",
        "fresh_days": "3–6 أسابيع في الثلاجة (أو 5–10 أيام في درجة حرارة الغرفة)",
        "fresh_tip": "احفظيه بعيداً عن الخضار الورقية والموز لأنه يفرز غاز الإيثيلين الذي يسرّع نضجها.",
        "rotten_tip": "يُستبعد فوراً؛ لأن تلف التفاح ينتقل سريعاً للثمار المجاورة وقد يرتبط بسموم فطرية.",
        "alt_uses_fresh": [
            "سلق وتحضير كومبوت أو حشوة فطائر ومخبوزات.",
            "تقطيعه لشرائح وإضافته للسلطات أو الشوفان أو تجفيفه.",
        ],
        "alt_uses_rotten": [
            "يُستبعد من الأكل فوراً؛ ويمكن توجيه بقاياه غير المصابة بالعفن الشديد للسماد العضوي."
        ],
        "compost_tip": "قشور وبقايا التفاح السليمة تتحلل جيداً في السماد العضوي بعد تقطيعها لقطع صغيرة.",
    },
    "banana": {
        "ar_name": "موز",
        "fresh_days": "2–5 أيام تقريباً في درجة حرارة الغرفة (حسب النضج)",
        "fresh_tip": "لفي أطراف العنق بورق بلاستيكي أو فويل لإبطاء نضجه، ولا تضعيه في الثلاجة إلا بعد النضج الكامل.",
        "rotten_tip": "غير مناسب للأكل الطازج إذا ظهرت عفن أو رائحة تخمر أو سواد مائي منتشر.",
        "alt_uses_fresh": [
            "عمل سموذي أو ميلك شيك أو بانكيك الموز.",
            "تقطيعه وتجميده لاستخدامه لاحقاً في الحلويات أو العصائر.",
        ],
        "alt_uses_rotten": [
            "لو كان ناضجاً جداً ومسوّداً من الخارج فقط بدون عفن أو رائحة كريهة: يمكن استخدامه في كيك الموز.",
            "لو كان طرياً/تالفاً أو غير صالح للأكل: يُحوّل إلى سماد عضوي بعد تقطيعه.",
        ],
        "compost_tip": "قشر الموز غني بالبوتاسيوم؛ تقطيعه لقطع صغيرة وإضافته للكمبوست يغذي التربة والنباتات.",
    },
    "bellpepper": {
        "ar_name": "فلفل رومي",
        "fresh_days": "1–2 أسبوع في درج الثلاجة داخل كيس مثقّب",
        "fresh_tip": "لا تغسليه قبل التخزين؛ الرطوبة الزائدة تسبب طراوة وتعفناً مبكراً.",
        "rotten_tip": "تخلّصي منه إذا لاحظتِ لزوجة أو بقع عفن طرية.",
        "alt_uses_fresh": [
            "إضافته للسلطات، الفاهيتا، البيتزا، أو تشويحه وحفظه في الفريزر."
        ],
        "alt_uses_rotten": [
            "يُستبعد إذا كان متعفناً أو لزجاً، ويمكن إضافة الأجزاء السليمة للسماد العضوي."
        ],
        "compost_tip": "بقايا الفلفل الرومي غير المتعفنة بشدة تتحلل بسهولة في السماد العضوي.",
    },
    "carrot": {
        "ar_name": "جزر",
        "fresh_days": "3–4 أسابيع في الثلاجة",
        "fresh_tip": "أزيلي الأوراق الخضراء إن وُجدت واحفظيه في وعاء أو كيس قليل الرطوبة ليظل مقرمشاً.",
        "rotten_tip": "يُستبعد إذا أصبح مطاطياً جداً أو ظهرت عليه بقع داكنة أو عفن.",
        "alt_uses_fresh": [
            "عصره كعصير طازج، أو سلقه وتفريزه للشوربات والطبخات."
        ],
        "alt_uses_rotten": [
            "يُستبعد من الأكل إذا كان متعفناً أو طرياً بشدة، ويمكن إضافته للسماد العضوي."
        ],
        "compost_tip": "قشور وبقايا الجزر مصدر جيد للمواد العضوية في السماد المنزلي.",
    },
    "cucumber": {
        "ar_name": "خيار",
        "fresh_days": "5–7 أيام في الثلاجة",
        "fresh_tip": "خزّنيه في مكان معتدل البرودة بعيداً عن الفواكه المنتجة للإيثيلين لتجنب اصفراره وطراوته.",
        "rotten_tip": "يُستبعد فوراً إذا صار لزجاً أو طرياً أو مائياً.",
        "alt_uses_fresh": [
            "تحضير السلطات أو الزبادي بالخيار أو شرائح الماء المنعش."
        ],
        "alt_uses_rotten": [
            "يُستبعد إذا كان لزجاً أو متعفناً، ويمكن إضافة بقاياه غير الفاسدة للسماد العضوي."
        ],
        "compost_tip": "الخيار يحتوي على نسبة عالية من الماء ويتحلل سريعاً عند تقطيعه في السماد العضوي.",
    },
    "mango": {
        "ar_name": "مانجو",
        "fresh_days": "4–8 أيام (تُترك لتنضج في حرارة الغرفة ثم تُنقل للثلاجة)",
        "fresh_tip": "المانجو الناضجة تُحفظ في الثلاجة لإبطاء فسادها، بينما غير الناضجة تبقى في حرارة الغرفة.",
        "rotten_tip": "يُستبعد فوراً إذا ظهرت رائحة تخمر/كحول أو بقع عفن أو طراوة شديدة.",
        "alt_uses_fresh": [
            "عمل عصير مانجو، سموذي، أو تقطيعها وتجميدها لحلويات لاحقة."
        ],
        "alt_uses_rotten": [
            "يُستبعد فوراً عند وجود عفن أو رائحة غير طبيعية؛ ويمكن توجيه البقايا المناسبة للسماد العضوي."
        ],
        "compost_tip": "قشور وبقايا المانجو غير المتعفنة بشدة يمكن إضافتها للسماد العضوي بعد تقطيعها.",
    },
    "orange": {
        "ar_name": "برتقال",
        "fresh_days": "1–3 أسابيع في مكان بارد أو في الثلاجة",
        "fresh_tip": "الاحتفاظ به بارداً يحافظ على عصارته وفيتامين C ويقلل نمو العفن.",
        "rotten_tip": "إذا ظهرت عليه طبقة عفن، يُستبعد فوراً ولا يُكتفى بقشطه لأن الجراثيم تنتشر.",
        "alt_uses_fresh": [
            "عصره وتجميد العصير، أو بشر القشر واستخدامه في الحلويات والمنظفات الطبيعية."
        ],
        "alt_uses_rotten": [
            "يُستبعد عند ظهور العفن؛ ويمكن إضافة القشور السليمة باعتدلة للسماد العضوي."
        ],
        "compost_tip": "أضيفي قشور الحمضيات بكميات معتدلة ومقطّعة لتجنب زيادة حموضة التربة.",
    },
    "potato": {
        "ar_name": "بطاطس",
        "fresh_days": "2–5 أسابيع في مكان مظلم وبارد وجيد التهوية",
        "fresh_tip": "احفظيها بعيداً عن الضوء المباشر وعن البصل حتى لا تسرّع الإنبات أو تخضر.",
        "rotten_tip": "تُستبعد الحبات الطرية أو المتعفنة أو ذات الرائحة الكريهة.",
        "alt_uses_fresh": [
            "سلقها أو هرسها أو عمل بطاطس فرن/ودجز للاستخدام السريع."
        ],
        "alt_uses_rotten": [
            "تُستبعد التالفة أو المتعفنة فوراً، وتُوجّه البقايا الصالحة للسماد العضوي."
        ],
        "compost_tip": "قشور البطاطس النظيفة والمقطّعة تضيف مادة عضوية مفيدة للسماد بعد تقطيعها.",
    },
    "strawberry": {
        "ar_name": "فراولة",
        "fresh_days": "3–7 أيام في الثلاجة في وعاء مفتوح أو ورق ماص للرطوبة",
        "fresh_tip": "لا تغسليها إلا قبل الأكل مباشرة، وتخلّصي فوراً من أي حبة متعفنة حتى لا تعدي الباقي.",
        "rotten_tip": "تُستبعد فوراً إذا ظهر عليها عفن أو طراوة مائية أو رائحة غير طبيعية.",
        "alt_uses_fresh": [
            "تحضير سموذي أو مربى أو تزيين الحلويات أو تجميدها."
        ],
        "alt_uses_rotten": [
            "يُستبعد من الأكل فوراً، ويمكن تحويل البقايا غير المصابة بعفن شديد للسماد العضوي."
        ],
        "compost_tip": "بقايا وأوراق الفراولة غير المتعفنة بشدة تتحلل بسهولة في السماد العضوي.",
    },
    "tomato": {
        "ar_name": "طماطم",
        "fresh_days": "4–7 أيام تقريباً حسب درجة النضج",
        "fresh_tip": "ضعيها بمقلوبية (العنق لأسفل) لتقليل دخول الرطوبة وفقدان القوام.",
        "rotten_tip": "تُستبعد فوراً عند وجود عفن أو تشققات طرية أو رائحة غير طبيعية.",
        "alt_uses_fresh": [
            "عصرها وتحضير صلصة طماطم وحفظها، أو إضافتها للشوربات والسلطات."
        ],
        "alt_uses_rotten": [
            "الطرية جداً بدون عفن أو رائحة فاسدة يمكن استخدامها في الطهي/الصلصة، والمتعفنة تُستبعد أو تُحوّل للسماد العضوي."
        ],
        "compost_tip": "بقايا الطماطم غير المصابة بعفن شديد تتحلل جيداً في السماد العضوي.",
    },
}

try:
    from smart_engine import FRUIT_VEG_GUIDE as _SMART_GUIDE  # type: ignore

    GUIDE = {**FALLBACK_GUIDE, **_SMART_GUIDE}
    GUIDE.setdefault("strawberry", FALLBACK_GUIDE["strawberry"])
except Exception:
    GUIDE = FALLBACK_GUIDE


def check_lighting(pil_image: Image.Image) -> str | None:
    gray = np.array(pil_image.convert("L"), dtype=np.float32)
    mean_brightness = float(gray.mean())
    if mean_brightness < 45:
        return "الإضاءة منخفضة جداً؛ قد يؤثر ذلك على دقة التمييز بين الطازج والتالف."
    if mean_brightness > 225:
        return "الإضاءة ساطعة جداً (تعريض زائد)؛ يُنصح بتقليل الوهج للحصول على نتيجة أدق."
    return None


def parse_label(pred_label: str) -> tuple[bool, str]:
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", pred_label or "")
    cleaned = re.sub(r"[_\-]+", " ", spaced).lower().strip()
    if cleaned.startswith("fresh "):
        return True, cleaned.replace("fresh ", "", 1).strip().replace(" ", "")
    if cleaned.startswith("rotten "):
        return False, cleaned.replace("rotten ", "", 1).strip().replace(" ", "")
    if cleaned.startswith("fresh"):
        return True, cleaned.replace("fresh", "", 1).replace("rotten", "", 1).strip().replace(" ", "")
    if cleaned.startswith("rotten"):
        return False, cleaned.replace("rotten", "", 1).replace("fresh", "", 1).strip().replace(" ", "")
    return True, cleaned.replace(" ", "")


def build_insight(pred_label: str, confidence: float, min_confidence_pct: float = 65.0) -> dict:
    is_fresh, base_item = parse_label(pred_label)
    info = GUIDE.get(
        base_item,
        {
            "ar_name": base_item.title() or pred_label,
            "fresh_days": "عدة أيام تقريباً حسب النوع والتخزين",
            "fresh_tip": "احفظيه في بيئة مناسبة لنوعه بعيداً عن الرطوبة الزائدة.",
            "rotten_tip": "يُستبعد لتجنب انتقال التلف أو أي مخاطر صحية.",
            "alt_uses_fresh": ["استخدامه في الوصفات المناسبة أو حفظه بالطريقة الصحيحة."],
            "alt_uses_rotten": ["استبعاده إذا كان تالفاً أو متعفناً، أو تحويله لسماد عضوي إن أمكن."],
            "compost_tip": "تقطيع البقايا العضوية غير المتعفنة بشدة يساعد على تحللها كسماد عضوي.",
        },
    )
    confidence_pct = round(float(confidence) * 100, 2)
    return {
        "raw_label": pred_label,
        "item_name": info["ar_name"],
        "status": "طازج (Fresh)" if is_fresh else "فاسد / تالف (Rotten)",
        "is_fresh": is_fresh,
        "confidence_pct": confidence_pct,
        "shelf_life": info["fresh_days"] if is_fresh else "غير صالح للاستخدام الطازج (يُستبعد)",
        "recommendation": info["fresh_tip"] if is_fresh else info["rotten_tip"],
        "alternative_uses": info["alt_uses_fresh"] if is_fresh else info["alt_uses_rotten"],
        "compost_guidance": info["compost_tip"],
        "warning": (
            "تنبيه: نسبة الثقة متوسطة/منخفضة؛ يُنصح بتصوير المنتج في إضاءة أوضح وبزاوية مباشرة."
            if confidence < 0.75
            else None
        ),
        "out_of_scope_alert": (
            f"نسبة الثقة ({confidence_pct}%) أقل من الحد المطلوب ({min_confidence_pct}%)."
            if confidence_pct < min_confidence_pct
            else None
        ),
    }


WEIGHTS_PATH = find_weights()
model = YOLO(str(WEIGHTS_PATH))

app = FastAPI(title="Freshness YOLOv8 Backend")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "weights_path": str(WEIGHTS_PATH),
        "classes": model.names,
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    top_k: int = Query(default=3, ge=1, le=20),
    min_confidence: float = Query(default=65.0, ge=0.0, le=100.0),
):
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="الملف فارغ.")

    try:
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except (UnidentifiedImageError, Exception) as exc:
        raise HTTPException(status_code=400, detail="تعذر قراءة الصورة؛ تأكدي من رفع صورة صالحة.") from exc

    lighting_note = check_lighting(img)
    res = model(img, verbose=False)[0]
    top_predictions = []

    if getattr(res, "probs", None) is not None:
        probs = res.probs.data.cpu().numpy()
        for idx in probs.argsort()[::-1][:top_k]:
            i = int(idx)
            top_predictions.append({
                "label": model.names[i],
                "confidence_pct": round(float(probs[i]) * 100, 2),
            })
    elif getattr(res, "boxes", None) is not None and len(res.boxes) > 0:
        detections = []
        for box in res.boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            detections.append({
                "label": model.names[cls_id],
                "confidence_pct": round(conf * 100, 2),
                "bbox": [round(float(v), 1) for v in box.xyxy[0].tolist()],
            })
        detections.sort(key=lambda x: x["confidence_pct"], reverse=True)
        top_predictions = detections[:top_k]

    if not top_predictions:
        return {
            "raw_label": None,
            "item_name": "غير محدد",
            "status": "لم يتم اكتشاف عنصر واضح",
            "is_fresh": False,
            "confidence_pct": 0.0,
            "shelf_life": None,
            "recommendation": "جرّبي تصوير المنتج في إضاءة أوضح وبزاوية مباشرة.",
            "alternative_uses": [],
            "compost_guidance": None,
            "warning": "لم يتم التعرف على أي صنف بوضوح.",
            "out_of_scope_alert": None,
            "lighting_note": lighting_note,
            "top_predictions": [],
        }

    best = top_predictions[0]
    output = build_insight(best["label"], best["confidence_pct"] / 100.0, min_confidence)
    output["lighting_note"] = lighting_note
    output["top_predictions"] = top_predictions
    if "bbox" in best:
        output["bbox"] = best["bbox"]
    return output