import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms


FRUIT_VEG_GUIDE = {
    "apple": {
        "ar_name": "تفاح",
        "fresh_days": "3–6 أسابيع في الثلاجة (أو 5–10 أيام في درجة حرارة الغرفة)",
        "fresh_tip": "احفظيه بعيداً عن الخضار الورقية والموز لأنه يفرز غاز الإيثيلين الذي يسرّع نضجها.",
        "rotten_tip": "يُستبعد فوراً؛ لأن تلف التفاح ينتقل سريعاً للثمار المجاورة وقد يرتبط بسموم فطرية.",
        "alt_uses_fresh": [
            "سلق وتحضير كومبوت أو حشوة فطائر ومخبوزات.",
            "تقطيعه لشرائح وإضافته للسلطات أو الشوفان أو تجفيفه."
        ],
        "alt_uses_rotten": [
            "يُستبعد من الأكل فوراً؛ ويمكن توجيه بقاياه غير المصابة بالعفن الشديد للسماد العضوي."
        ],
        "compost_tip": "قشور وبقايا التفاح السليمة تتحلل جيداً في السماد العضوي بعد تقطيعها لقطع صغيرة."
    },
    "banana": {
        "ar_name": "موز",
        "fresh_days": "2–5 أيام تقريباً في درجة حرارة الغرفة (حسب النضج)",
        "fresh_tip": "لفي أطراف العنق بورق بلاستيكي أو فويل لإبطاء نضجه، ولا تضعيه في الثلاجة إلا بعد النضج الكامل.",
        "rotten_tip": "غير مناسب للأكل الطازج إذا ظهرت عفن أو رائحة تخمر أو سواد مائي منتشر.",
        "alt_uses_fresh": [
            "عمل سموذي أو ميلك شيك أو بانكيك الموز.",
            "تقطيعه وتجميده لاستخدامه لاحقاً في الحلويات أو العصائر."
        ],
        "alt_uses_rotten": [
            "لو كان ناضجاً جداً ومسوّداً من الخارج فقط بدون عفن أو رائحة كريهة: يمكن استخدامه في كيك الموز.",
            "لو كان طرياً/تالفاً أو غير صالح للأكل: يُحوّل إلى سماد عضوي بعد تقطيعه."
        ],
        "compost_tip": "قشر الموز غني بالبوتاسيوم؛ تقطيعه لقطع صغيرة وإضافته للكمبوست يغذي التربة والنباتات."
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
        "compost_tip": "بقايا الفلفل الرومي غير المتعفنة بشدة تتحلل بسهولة في السماد العضوي."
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
        "compost_tip": "قشور وبقايا الجزر مصدر جيد للمواد العضوية في السماد المنزلي."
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
        "compost_tip": "الخيار يحتوي على نسبة عالية من الماء ويتحلل سريعاً عند تقطيعه في السماد العضوي."
    },
    "mango": {
        "ar_name": "مانجو",
        "fresh_days": "4–8 أيام (تُترك لتنضج في حرارة الغرفة ثم تُنقل للثلاجة)",
        "fresh_tip": "المانجو الناضجة تُحفظ في الثلاجة لإبطاء فسادها، بينما غير الناضجة تبقى في حرارة الغرفة.",
        "rotten_tip": "يُستبعد إذا ظهرت رائحة تخمر/كحول أو بقع عفن أو طراوة شديدة.",
        "alt_uses_fresh": [
            "عمل عصير مانجو، سموذي، أو تقطيعها وتجميدها لحلويات لاحقة."
        ],
        "alt_uses_rotten": [
            "يُستبعد فوراً عند وجود عفن أو رائحة غير طبيعية؛ ويمكن توجيه البقايا المناسبة للسماد العضوي."
        ],
        "compost_tip": "قشور وبقايا المانجو غير المتعفنة بشدة يمكن إضافتها للسماد العضوي بعد تقطيعها."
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
            "يُستبعد عند ظهور العفن؛ ويمكن إضافة القشور السليمة باعتدال للسماد العضوي."
        ],
        "compost_tip": "أضيفي قشور الحمضيات بكميات معتدلة ومقطّعة لتجنب زيادة حموضة التربة."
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
        "compost_tip": "قشور البطاطس النظيفة والمقطّعة تضيف مادة عضوية مفيدة للسماد بعد تقطيعها."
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
        "compost_tip": "بقايا الطماطم غير المصابة بعفن شديد تتحلل جيداً في السماد العضوي."
    },
    "strawberry": {
        "ar_name": "فراولة",
        "fresh_days": "2-4 أيام تقريباً في الثلاجة حسب درجة النضج",
        "fresh_tip": "احفظيها جافة وغير مغسولة في وعاء جيد التهوية أو مبطن بمنديل ورق في الثلاجة، واغسليها قبل الأكل مباشرة.",
        "rotten_tip": "تُستبعد فوراً عند ظهور عفن أبيض أو رمادي، أو طراوة مفرطة أو تسرب سوائل أو رائحة غير طبيعية.",
        "alt_uses_fresh": [
            "هرسها أو تقطيعها وإضافتها للزبادي أو الشوفان أو العصائر",
            "عمل مربى أو صوص فراولة سريع للحلويات",
        ],
        "alt_uses_rotten": [
            "تُستبعد الثمار المتعفنة ولا تُستخدم، ويمكن عزل الأجزاء السليمة جداً إن وُجدت دون أي عفن",
        ],
        "compost_tip": "بقايا أوراق الفراولة والثمار غير المتعفنة مناسبة للسماد العضوي بعد تقطيعها.",
    },
}


def check_image_lighting(pil_image: Image.Image) -> str | None:
    gray = np.array(pil_image.convert("L"), dtype=np.float32)
    mean_brightness = float(gray.mean())
    if mean_brightness < 45:
        return "الإضاءة منخفضة جداً؛ قد يؤثر ذلك على دقة التمييز بين الطازج والتالف."
    if mean_brightness > 225:
        return "الإضاءة ساطعة جداً (تعريض زائد)؛ يُنصح بتقليل الوهج للحصول على نتيجة أدق."
    return None


def build_product_insight(pred_label: str, confidence: float, min_confidence_pct: float = 65.0) -> dict:
    lower_label = pred_label.lower()
    is_fresh = lower_label.startswith("fresh")
    base_item = lower_label.replace("fresh", "", 1).replace("rotten", "", 1).strip()

    info = FRUIT_VEG_GUIDE.get(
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

    confidence_pct = round(confidence * 100, 2)
    low_confidence_warning = (
        "تنبيه: نسبة الثقة متوسطة/منخفضة؛ يُنصح بتصوير المنتج في إضاءة أوضح وبزاوية مباشرة."
        if confidence < 0.75
        else None
    )
    out_of_scope_alert = (
        f"نسبة الثقة ({confidence_pct}%) أقل من الحد المطلوب ({min_confidence_pct}%). قد يكون المنتج خارج الـ 20 فئة المدعومة أو الصورة غير واضحة."
        if confidence_pct < min_confidence_pct
        else None
    )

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
        "warning": low_confidence_warning,
        "out_of_scope_alert": out_of_scope_alert,
    }


class FreshnessClassifier:
    def __init__(self, model_path: str, classes_path: str, device: str | None = None, min_confidence_pct: float = 65.0):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.min_confidence_pct = min_confidence_pct

        with open(classes_path, "r", encoding="utf-8") as f:
            self.classes = json.load(f)

        self.model = models.mobilenet_v2(weights=None)
        self.model.classifier[1] = nn.Linear(self.model.last_channel, len(self.classes))
        state_dict = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

       self.transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]) 

    def predict_image(self, image_source, top_k: int = 3) -> dict:
        try:
            if isinstance(image_source, (str, Path)):
                img = Image.open(image_source).convert("RGB")
            else:
                img = Image.open(image_source).convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError("تعذر قراءة الصورة؛ تأكدي من رفع ملف صورة صالح (JPG/PNG/WEBP).") from exc

        lighting_note = check_image_lighting(img)
        tensor = self.transform(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            probs = torch.softmax(self.model(tensor), dim=1)[0]
            top_probs, top_indices = torch.topk(probs, k=min(top_k, len(self.classes)))

        top_predictions = [
            {
                "label": self.classes[idx.item()],
                "confidence_pct": round(prob.item() * 100, 2),
            }
            for prob, idx in zip(top_probs, top_indices)
        ]

        best = top_predictions[0]
        insight = build_product_insight(
            best["label"],
            best["confidence_pct"] / 100.0,
            min_confidence_pct=self.min_confidence_pct,
        )
        insight["lighting_note"] = lighting_note
        insight["top_predictions"] = top_predictions
        insight["pil_image"] = img
        insight["input_tensor"] = tensor
        return insight


def evaluate_batch_results(results_list: list[dict]) -> dict:
    total = len(results_list)
    fresh_count = sum(1 for r in results_list if r.get("is_fresh"))
    rotten_count = total - fresh_count

    enriched = []
    for item in results_list:
        conf = item.get("confidence_pct", 0.0)
        is_fresh = item.get("is_fresh", False)

        if not is_fresh:
            action_level = "استبعاد فوري / سماد عضوي (عالي الخطورة)"
        elif conf >= 85.0:
            action_level = "ممتاز وطازج (جاهز للاستخدام أو التخزين)"
        else:
            action_level = "مقبول مع مراجعة بصرية (متوسط الثقة)"

        item_copy = dict(item)
        item_copy["action_level"] = action_level
        enriched.append(item_copy)

    fresh_ratio = round((fresh_count / total) * 100, 2) if total > 0 else 0.0
    return {
        "total_items": total,
        "fresh_count": fresh_count,
        "rotten_count": rotten_count,
        "fresh_percentage": fresh_ratio,
        "items": enriched,
    }


def generate_gradcam_overlay(model, input_tensor, pil_image: Image.Image) -> Image.Image:
    model.eval()
    gradients = []
    activations = []
    target_layer = model.features[-1]

    def forward_hook(_, __, output):
        activations.append(output.detach())

    def backward_hook(_, __, grad_output):
        gradients.append(grad_output[0].detach())

    fwd_handle = target_layer.register_forward_hook(forward_hook)
    bwd_handle = target_layer.register_full_backward_hook(backward_hook)

    try:
        model.zero_grad()
        output = model(input_tensor)
        target_class = output.argmax(dim=1).item()
        score = output[0, target_class]
        score.backward()

        grads = gradients[0][0]
        acts = activations[0][0]
        weights = grads.mean(dim=(1, 2))

        cam = torch.zeros(acts.shape[1:], dtype=torch.float32, device=acts.device)
        for c, w in enumerate(weights):
            cam += w * acts[c]

        cam = F.relu(cam)
        cam_np = cam.cpu().numpy()
        if cam_np.max() > 0:
            cam_np = cam_np / cam_np.max()

        orig_rgb = np.array(pil_image.convert("RGB"))
        h, w, _ = orig_rgb.shape
        heatmap = cv2.resize(cam_np, (w, h))
        heatmap_uint8 = np.uint8(255 * heatmap)
        heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

        overlay = np.uint8(0.55 * orig_rgb + 0.45 * heatmap_color)
        return Image.fromarray(overlay)
    finally:
        fwd_handle.remove()
        bwd_handle.remove()


class InspectionSession:
    def __init__(self):
        self.records = []

    def add_result(self, filename: str, insight: dict):
        self.records.append({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "filename": filename,
            "item_name": insight["item_name"],
            "status": insight["status"],
            "confidence_pct": insight["confidence_pct"],
            "shelf_life": insight["shelf_life"],
            "recommendation": insight["recommendation"],
            "compost_guidance": insight["compost_guidance"],
            "warning": insight.get("warning") or "",
            "out_of_scope_alert": insight.get("out_of_scope_alert") or "",
        })

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.records)

    def to_csv_bytes(self) -> bytes:
        return self.to_dataframe().to_csv(index=False).encode("utf-8-sig")

    def to_json_bytes(self) -> bytes:
        return json.dumps(self.records, ensure_ascii=False, indent=2).encode("utf-8")
