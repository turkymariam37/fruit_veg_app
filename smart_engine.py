from datetime import datetime
import json
from pathlib import Path
from typing import Optional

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
        "en_name": "Apple",
        "fresh_days": {
            "ar": (
                "3–6 أسابيع في الثلاجة (أو 5–10 أيام في درجة حرارة الغرفة)"
            ),
            "en": "3–6 weeks in the fridge (or 5–10 days at room temperature)",
        },
        "fresh_tip": {
            "ar": (
                "احفظيه بعيداً عن الخضار الورقية والموز لأنه يفرز غاز"
                " الإيثيلين الذي يسرّع نضجها."
            ),
            "en": (
                "Keep away from leafy greens and bananas as it releases"
                " ethylene gas that speeds ripening."
            ),
        },
        "rotten_tip": {
            "ar": (
                "يُستبعد فوراً؛ لأن تلف التفاح ينتقل سريعاً للثمار المجاورة"
                " وقد يرتبط بسموم فطرية."
            ),
            "en": (
                "Discard immediately; apple spoilage spreads quickly to nearby"
                " produce and may involve mycotoxins."
            ),
        },
        "alt_uses_fresh": {
            "ar": [
                "سلق وتحضير كومبوت أو حشوة فطائر ومخبوزات.",
                "تقطيعه لشرائح وإضافته للسلطات أو الشوفان أو تجفيفه.",
            ],
            "en": [
                "Simmer into compote or pastry/baked-good fillings.",
                "Slice into salads, oatmeal, or dehydrate as chips.",
            ],
        },
        "alt_uses_rotten": {
            "ar": [
                "يُستبعد من الأكل فوراً؛ ويمكن توجيه بقاياه غير المصابة"
                " بالعفن الشديد للسماد العضوي."
            ],
            "en": [
                "Discard from food use immediately; non-severely moldy scraps"
                " can go to compost."
            ],
        },
        "compost_tip": {
            "ar": (
                "قشور وبقايا التفاح السليمة تتحلل جيداً في السماد العضوي بعد"
                " تقطيعها لقطع صغيرة."
            ),
            "en": (
                "Healthy apple peels and scraps compost well once chopped into"
                " small pieces."
            ),
        },
    },
    "banana": {
        "ar_name": "موز",
        "en_name": "Banana",
        "fresh_days": {
            "ar": "2–5 أيام تقريباً في درجة حرارة الغرفة (حسب النضج)",
            "en": "2–5 days approximately at room temperature (by ripeness)",
        },
        "fresh_tip": {
            "ar": (
                "لفي أطراف العنق بورق بلاستيكي أو فويل لإبطاء نضجه، ولا تضعيه"
                " في الثلاجة إلا بعد النضج الكامل."
            ),
            "en": (
                "Wrap crown stems in plastic wrap or foil to slow ripening;"
                " refrigerate only once ripe."
            ),
        },
        "rotten_tip": {
            "ar": (
                "غير مناسب للأكل الطازج إذا ظهرت عفن أو رائحة تخمر أو سواد"
                " مائي منتشر."
            ),
            "en": (
                "Not suitable for fresh eating if moldy, fermenting, or"
                " watery-darkened throughout."
            ),
        },
        "alt_uses_fresh": {
            "ar": [
                "عمل سموذي أو ميلك شيك أو بانكيك الموز.",
                "تقطيعه وتجميده لاستخدامه لاحقاً في الحلويات أو العصائر.",
            ],
            "en": [
                "Blend into smoothies, milkshakes, or banana pancakes.",
                "Slice and freeze for smoothies or baking later.",
            ],
        },
        "alt_uses_rotten": {
            "ar": [
                (
                    "لو كان ناضجاً جداً ومسوّداً من الخارج فقط بدون عفن أو رائحة"
                    " كريهة: يمكن استخدامه في كيك الموز."
                ),
                (
                    "لو كان طرياً/تالفاً أو غير صالح للأكل: يُحوّل إلى سماد عضوي"
                    " بعد تقطيعه."
                ),
            ],
            "en": [
                (
                    "If overripe with darkened peel only (no mold or off odor),"
                    " use in banana bread/cake."
                ),
                (
                    "If mushy/spoiled or unfit to eat, chop and add to"
                    " compost."
                ),
            ],
        },
        "compost_tip": {
            "ar": (
                "قشر الموز غني بالبوتاسيوم؛ تقطيعه لقطع صغيرة وإضافته للكمبوست"
                " يغذي التربة والنباتات."
            ),
            "en": (
                "Banana peels are rich in potassium; chopping them small helps"
                " enrich compost."
            ),
        },
    },
    "bellpepper": {
        "ar_name": "فلفل رومي",
        "en_name": "Bell Pepper",
        "fresh_days": {
            "ar": "1–2 أسبوع في درج الثلاجة داخل كيس مثقّب",
            "en": "1–2 weeks in the crisper drawer in a perforated bag",
        },
        "fresh_tip": {
            "ar": (
                "لا تغسليه قبل التخزين؛ الرطوبة الزائدة تسبب طراوة وتعفناً"
                " مبكراً."
            ),
            "en": (
                "Avoid washing before storage; excess moisture causes early"
                " softening and rot."
            ),
        },
        "rotten_tip": {
            "ar": "تخلّصي منه إذا لاحظتِ لزوجة أو بقع عفن طرية.",
            "en": "Discard if slimy, mushy, or showing soft mold spots.",
        },
        "alt_uses_fresh": {
            "ar": [
                "إضافته للسلطات، الفاهيتا، البيتزا، أو تشويحه وحفظه في الفريزر."
            ],
            "en": [
                "Use in salads, fajitas, pizza, or sauté and freeze for later."
            ],
        },
        "alt_uses_rotten": {
            "ar": [
                "يُستبعد إذا كان متعفناً أو لزجاً، ويمكن إضافة الأجزاء السليمة"
                " للسماد العضوي."
            ],
            "en": [
                "Discard if moldy or slimy; healthy trimmings may go to"
                " compost."
            ],
        },
        "compost_tip": {
            "ar": (
                "بقايا الفلفل الرومي غير المتعفنة بشدة تتحلل بسهولة في السماد"
                " العضوي."
            ),
            "en": (
                "Non-severely moldy bell pepper scraps break down easily in"
                " compost."
            ),
        },
    },
    "carrot": {
        "ar_name": "جزر",
        "en_name": "Carrot",
        "fresh_days": {
            "ar": "3–4 أسابيع في الثلاجة",
            "en": "3–4 weeks in the refrigerator",
        },
        "fresh_tip": {
            "ar": (
                "أزيلي الأوراق الخضراء إن وُجدت واحفظيه في وعاء أو كيس قليل"
                " الرطوبة ليظل مقرمشاً."
            ),
            "en": (
                "Remove leafy tops if attached and store in a slightly humid"
                " bag/container to stay crisp."
            ),
        },
        "rotten_tip": {
            "ar": (
                "يُستبعد إذا أصبح مطاطياً جداً أو ظهرت عليه بقع داكنة أو عفن."
            ),
            "en": (
                "Discard if overly rubbery, darkened, or showing mold/rot."
            ),
        },
        "alt_uses_fresh": {
            "ar": ["عصره كعصير طازج، أو سلقه وتفريزه للشوربات والطبخات."],
            "en": ["Juice fresh, or boil/blanch and freeze for soups and stews."],
        },
        "alt_uses_rotten": {
            "ar": [
                "يُستبعد من الأكل إذا كان متعفناً أو طرياً بشدة، ويمكن إضافته"
                " للسماد العضوي."
            ],
            "en": [
                "Discard from food use if moldy or heavily softened; add"
                " suitable scraps to compost."
            ],
        },
        "compost_tip": {
            "ar": (
                "قشور وبقايا الجزر مصدر جيد للمواد العضوية في السماد المنزلي."
            ),
            "en": (
                "Carrot peels and trimmings are a good organic addition to"
                " home compost."
            ),
        },
    },
    "cucumber": {
        "ar_name": "خيار",
        "en_name": "Cucumber",
        "fresh_days": {
            "ar": "5–7 أيام في الثلاجة",
            "en": "5–7 days in the refrigerator",
        },
        "fresh_tip": {
            "ar": (
                "خزّنيه في مكان معتدل البرودة بعيداً عن الفواكه المنتجة"
                " للإيثيلين لتجنب اصفراره وطراوته."
            ),
            "en": (
                "Store moderately chilled away from ethylene-producing fruits to"
                " prevent yellowing and softness."
            ),
        },
        "rotten_tip": {
            "ar": "يُستبعد فوراً إذا صار لزجاً أو طرياً أو مائياً.",
            "en": "Discard immediately if slimy, mushy, or waterlogged.",
        },
        "alt_uses_fresh": {
            "ar": ["تحضير السلطات أو الزبادي بالخيار أو شرائح الماء المنعش."],
            "en": ["Make salads, cucumber yogurt, or infused water slices."],
        },
        "alt_uses_rotten": {
            "ar": [
                "يُستبعد إذا كان لزجاً أو متعفناً، ويمكن إضافة بقاياه غير"
                " الفاسدة للسماد العضوي."
            ],
            "en": [
                "Discard if slimy or moldy; unspoiled scraps can go to"
                " compost."
            ],
        },
        "compost_tip": {
            "ar": (
                "الخيار يحتوي على نسبة عالية من الماء ويتحلل سريعاً عند تقطيعه"
                " في السماد العضوي."
            ),
            "en": (
                "Cucumbers have high water content and decompose quickly when"
                " chopped into compost."
            ),
        },
    },
    "mango": {
        "ar_name": "مانجو",
        "en_name": "Mango",
        "fresh_days": {
            "ar": (
                "4–8 أيام (تُترك لتنضج في حرارة الغرفة ثم تُنقل للثلاجة)"
            ),
            "en": (
                "4–8 days (ripen at room temperature, then move to the fridge)"
            ),
        },
        "fresh_tip": {
            "ar": (
                "المانجو الناضجة تُحفظ في الثلاجة لإبطاء فسادها، بينما غير"
                " الناضجة تبقى في حرارة الغرفة."
            ),
            "en": (
                "Refrigerate ripe mangoes to slow spoilage; keep unripe ones at"
                " room temperature first."
            ),
        },
        "rotten_tip": {
            "ar": (
                "يُستبعد إذا ظهرت رائحة تخمر/كحول أو بقع عفن أو طراوة شديدة."
            ),
            "en": (
                "Discard if fermented/alcoholic odor, mold spots, or severe"
                " softness appear."
            ),
        },
        "alt_uses_fresh": {
            "ar": [
                "عمل عصير مانجو، سموذي، أو تقطيعها وتجميدها لحلويات لاحقة."
            ],
            "en": ["Make mango juice, smoothies, or cube and freeze for desserts."],
        },
        "alt_uses_rotten": {
            "ar": [
                "يُستبعد فوراً عند وجود عفن أو رائحة غير طبيعية؛ ويمكن توجيه"
                " البقايا المناسبة للسماد العضوي."
            ],
            "en": [
                "Discard immediately if moldy or off-smelling; suitable trimmings"
                " may go to compost."
            ],
        },
        "compost_tip": {
            "ar": (
                "قشور وبقايا المانجو غير المتعفنة بشدة يمكن إضافتها للسماد"
                " العضوي بعد تقطيعها."
            ),
            "en": (
                "Non-severely moldy mango peels and scraps can be chopped and"
                " added to compost."
            ),
        },
    },
    "orange": {
        "ar_name": "برتقال",
        "en_name": "Orange",
        "fresh_days": {
            "ar": "1–3 أسابيع في مكان بارد أو في الثلاجة",
            "en": "1–3 weeks in a cool spot or in the refrigerator",
        },
        "fresh_tip": {
            "ar": (
                "الاحتفاظ به بارداً يحافظ على عصارته وفيتامين C ويقلل نمو"
                " العفن."
            ),
            "en": (
                "Keeping oranges cool preserves juice and vitamin C while slowing"
                " mold growth."
            ),
        },
        "rotten_tip": {
            "ar": (
                "إذا ظهرت عليه طبقة عفن، يُستبعد فوراً ولا يُكتفى بقشطه لأن"
                " الجراثيم تنتشر."
            ),
            "en": (
                "If mold appears, discard immediately rather than trimming,"
                " as spores spread easily."
            ),
        },
        "alt_uses_fresh": {
            "ar": [
                "عصره وتجميد العصير، أو بشر القشر واستخدامه في الحلويات"
                " والمنظفات الطبيعية."
            ],
            "en": [
                "Juice and freeze juice, or zest peel for baking and natural"
                " cleaners."
            ],
        },
        "alt_uses_rotten": {
            "ar": (
                "يُستبعد عند ظهور العفن؛ ويمكن إضافة القشور السليمة باعتدال"
                " للسماد العضوي."
            ),
            "en": [
                "Discard if moldy; healthy peels can be added sparingly to"
                " compost."
            ],
        },
        "compost_tip": {
            "ar": (
                "أضيفي قشور الحمضيات بكميات معتدلة ومقطّعة لتجنب زيادة حموضة"
                " التربة."
            ),
            "en": (
                "Add citrus peels in moderate, chopped amounts to avoid raising"
                " compost acidity."
            ),
        },
    },
    "potato": {
        "ar_name": "بطاطس",
        "en_name": "Potato",
        "fresh_days": {
            "ar": "2–5 أسابيع في مكان مظلم وبارد وجيد التهوية",
            "en": "2–5 weeks in a dark, cool, well-ventilated place",
        },
        "fresh_tip": {
            "ar": (
                "احفظيها بعيداً عن الضوء المباشر وعن البصل حتى لا تسرّع الإنبات"
                " أو تخضر."
            ),
            "en": (
                "Keep away from direct light and onions to delay sprouting or"
                " greening."
            ),
        },
        "rotten_tip": {
            "ar": "تُستبعد الحبات الطرية أو المتعفنة أو ذات الرائحة الكريهة.",
            "en": "Discard soft, moldy, or foul-smelling tubers.",
        },
        "alt_uses_fresh": {
            "ar": ["سلقها أو هرسها أو عمل بطاطس فرن/ودجز للاستخدام السريع."],
            "en": ["Boil, mash, or bake into wedges for quick meal prep."],
        },
        "alt_uses_rotten": {
            "ar": (
                "تُستبعد التالفة أو المتعفنة فوراً، وتُوجّه البقايا الصالحة"
                " للسماد العضوي."
            ),
            "en": [
                "Discard spoiled or moldy potatoes immediately; send suitable"
                " scraps to compost."
            ],
        },
        "compost_tip": {
            "ar": (
                "قشور البطاطس النظيفة والمقطّعة تضيف مادة عضوية مفيدة للسماد"
                " بعد تقطيعها."
            ),
            "en": (
                "Clean, chopped potato peels add useful organic matter to"
                " compost."
            ),
        },
    },
    "tomato": {
        "ar_name": "طماطم",
        "en_name": "Tomato",
        "fresh_days": {
            "ar": "4–7 أيام تقريباً حسب درجة النضج",
            "en": "4–7 days approximately depending on ripeness",
        },
        "fresh_tip": {
            "ar": (
                "ضعيها بمقلوبية (العنق لأسفل) لتقليل دخول الرطوبة وفقدان"
                " القوام."
            ),
            "en": (
                "Store stem-side down to reduce moisture entry and firmness"
                " loss."
            ),
        },
        "rotten_tip": {
            "ar": (
                "تُستبعد فوراً عند وجود عفن أو تشققات طرية أو رائحة غير"
                " طبيعية."
            ),
            "en": (
                "Discard immediately if moldy, split and soft, or smelling"
                " off."
            ),
        },
        "alt_uses_fresh": {
            "ar": (
                "عصرها وتحضير صلصة طماطم وحفظها، أو إضافتها للشوربات"
                " والسلطات."
            ),
            "en": ["Blend into sauce and store, or add to soups and salads."],
        },
        "alt_uses_rotten": {
            "ar": (
                "الطرية جداً بدون عفن أو رائحة فاسدة يمكن استخدامها في"
                " الطهي/الصلصة، والمتعفنة تُستبعد أو تُحوّل للسماد العضوي."
            ),
            "en": (
                "Very soft tomatoes without mold or foul odor can go into"
                " cooked sauce; moldy ones go to discard/compost."
            ),
        },
        "compost_tip": {
            "ar": (
                "بقايا الطماطم غير المصابة بعفن شديد تتحلل جيداً في السماد"
                " العضوي."
            ),
            "en": (
                "Tomato scraps without heavy mold decompose well in compost."
            ),
        },
    },
    "strawberry": {
        "ar_name": "فراولة",
        "en_name": "Strawberry",
        "fresh_days": {
            "ar": "2-4 أيام تقريباً في الثلاجة حسب درجة النضج",
            "en": "2–4 days approximately in the fridge depending on ripeness",
        },
        "fresh_tip": {
            "ar": (
                "احفظيها جافة وغير مغسولة في وعاء جيد التهوية أو مبطن بمنديل"
                " ورق في الثلاجة، واغسليها قبل الأكل مباشرة."
            ),
            "en": (
                "Keep dry and unwashed in a ventilated or paper-towel-lined"
                " container in the fridge; wash right before eating."
            ),
        },
        "rotten_tip": {
            "ar": (
                "تُستبعد فوراً عند ظهور عفن أبيض أو رمادي، أو طراوة مفرطة أو"
                " تسرب سوائل أو رائحة غير طبيعية."
            ),
            "en": (
                "Discard immediately if white/gray mold, mushiness, leaking,"
                " or off odor appears."
            ),
        },
        "alt_uses_fresh": {
            "ar": [
                "هرسها أو تقطيعها وإضافتها للزبادي أو الشوفان أو العصائر",
                "عمل مربى أو صوص فراولة سريع للحلويات",
            ],
            "en": [
                "Mash or slice into yogurt, oats, or smoothies.",
                "Make quick strawberry compote/sauce for desserts.",
            ],
        },
        "alt_uses_rotten": {
            "ar": (
                "تُستبعد الثمار المتعفنة ولا تُستخدم، ويمكن عزل الأجزاء"
                " السليمة جداً إن وُجدت دون أي عفن"
            ),
            "en": (
                "Discard moldy berries; isolate only completely firm, mold-free"
                " parts if any."
            ),
        },
        "compost_tip": {
            "ar": (
                "بقايا أوراق الفراولة والثمار غير المتعفنة مناسبة للسماد"
                " العضوي بعد تقطيعها."
            ),
            "en": (
                "Strawberry tops and non-moldy scraps are suitable for compost"
                " once chopped."
            ),
        },
    },
}
def _pick_lang_text(val, lang: str = "ar"):
  if isinstance(val, dict):
    return val.get(lang) or val.get("ar") or val.get("en") or ""
  return "" if val is None else val


def _pick_lang_list(val, lang: str = "ar") -> list:
  if isinstance(val, dict):
    chosen = val.get(lang) or val.get("ar") or val.get("en") or []
    return list(chosen) if isinstance(chosen, (list, tuple)) else [chosen]
  if isinstance(val, (list, tuple)):
    return list(val)
  return [val] if val else []


def check_image_lighting(pil_image: Image.Image) -> Optional[dict]:
  gray = np.array(pil_image.convert("L"), dtype=np.float32)
  mean_brightness = float(gray.mean())
  if mean_brightness < 45:
    return {
        "ar": (
            "الإضاءة منخفضة جداً؛ قد يؤثر ذلك على دقة التمييز بين الطازج"
            " والتالف."
        ),
        "en": (
            "Lighting is very low; this may affect accuracy in distinguishing"
            " fresh vs. rotten produce."
        ),
    }
  if mean_brightness > 225:
    return {
        "ar": (
            "الإضاءة ساطعة جداً (تعريض زائد)؛ يُنصح بتقليل الوهج للحصول على"
            " نتيجة أدق."
        ),
        "en": (
            "Lighting is overly bright (overexposed); reduce glare for a more"
            " accurate result."
        ),
    }
  return None


def build_product_insight(
    pred_label: str, confidence: float, min_confidence_pct: float = 65.0
) -> dict:
  lower_label = pred_label.lower().replace("_", " ").replace("-", " ").strip()
  if lower_label.startswith("fresh "):
    is_fresh = True
    base_item = lower_label.replace("fresh ", "", 1).strip().replace(" ", "")
  elif lower_label.startswith("rotten "):
    is_fresh = False
    base_item = lower_label.replace("rotten ", "", 1).strip().replace(" ", "")
  else:
    is_fresh = lower_label.startswith("fresh")
    base_item = (
        lower_label.replace("fresh", "", 1)
        .replace("rotten", "", 1)
        .strip()
        .replace(" ", "")
    )

  fallback_title = base_item.title() or pred_label
  info = FRUIT_VEG_GUIDE.get(
      base_item,
      {
          "ar_name": fallback_title,
          "en_name": fallback_title,
          "fresh_days": {
              "ar": "عدة أيام تقريباً حسب النوع والتخزين",
              "en": "A few days approximately depending on type and storage",
          },
          "fresh_tip": {
              "ar": (
                  "احفظيه في بيئة مناسبة لنوعه بعيداً عن الرطوبة الزائدة."
              ),
              "en": (
                  "Store in suitable conditions for its type away from excess"
                  " moisture."
              ),
          },
          "rotten_tip": {
              "ar": "يُستبعد لتجنب انتقال التلف أو أي مخاطر صحية.",
              "en": (
                  "Discard to avoid spreading spoilage or potential"
                  " food-safety risks."
              ),
          },
          "alt_uses_fresh": {
              "ar": ["استخدامه في الوصفات المناسبة أو حفظه بالطريقة الصحيحة."],
              "en": ["Use in suitable recipes or store properly for later use."],
          },
          "alt_uses_rotten": {
              "ar": [
                  "استبعاده إذا كان تالفاً أو متعفناً، أو تحويله لسماد عضوي إن"
                  " أمكن."
              ],
              "en": ["Discard if spoiled or moldy, or compost if appropriate."],
          },
          "compost_tip": {
              "ar": (
                  "تقطيع البقايا العضوية غير المتعفنة بشدة يساعد على تحللها"
                  " كسماد عضوي."
              ),
              "en": (
                  "Chopping non-severely moldy organic scraps helps"
                  " composting."
              ),
          },
      },
  )

  confidence_pct = round(float(confidence) * 100, 2)
  low_confidence_warning = (
      {
          "ar": (
              "تنبيه: نسبة الثقة متوسطة/منخفضة؛ يُنصح بتصوير المنتج في إضاءة"
              " أوضح وبزاوية مباشرة."
          ),
          "en": (
              "Warning: confidence is moderate/low; retake in clearer lighting"
              " and a direct angle."
          ),
      }
      if confidence_pct < 75.0
      else None
  )
  out_of_scope_alert = (
      {
          "ar": (
              f"نسبة الثقة ({confidence_pct}%) أقل من الحد المطلوب"
              f" ({min_confidence_pct}%). قد يكون المنتج خارج الـ 20 فئة"
              " المدعومة أو الصورة غير واضحة."
          ),
          "en": (
              f"Confidence ({confidence_pct}%) is below the threshold"
              f" ({min_confidence_pct}%). The item may be outside the 20"
              " supported classes or the image is unclear."
          ),
      }
      if confidence_pct < min_confidence_pct
      else None
  )

  return {
      "raw_label": pred_label,
      "item_name": {"ar": info["ar_name"], "en": info["en_name"]},
      "status": {
          "ar": "طازج (Fresh)" if is_fresh else "فاسد / تالف (Rotten)",
          "en": "Fresh" if is_fresh else "Rotten",
      },
      "is_fresh": is_fresh,
      "confidence_pct": confidence_pct,
      "shelf_life": (
          info["fresh_days"]
          if is_fresh
          else {
              "ar": "غير صالح للاستخدام الطازج (يُستبعد)",
              "en": "Not suitable for fresh use (discard)",
          }
      ),
      "recommendation": info["fresh_tip"] if is_fresh else info["rotten_tip"],
      "alternative_uses": (
          info["alt_uses_fresh"] if is_fresh else info["alt_uses_rotten"]
      ),
      "compost_guidance": info["compost_tip"],
      "warning": low_confidence_warning,
      "out_of_scope_alert": out_of_scope_alert,
  }


class FreshnessClassifier:

  def __init__(
      self,
      model_path: str,
      classes_path: str,
      device: Optional[str] = None,
      min_confidence_pct: float = 65.0,
  ):
    self.device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    self.min_confidence_pct = float(min_confidence_pct)

    with open(classes_path, "r", encoding="utf-8") as f:
      self.classes = json.load(f)

    checkpoint = torch.load(model_path, map_location=self.device)
    state_dict = (
        checkpoint["model_state_dict"]
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
        else checkpoint
    )

    self.model = models.mobilenet_v2(weights=None)
    in_features = self.model.classifier[-1].in_features
    if any(k.startswith("classifier.0.") for k in state_dict.keys()):
      self.model.classifier = nn.Sequential(
          nn.Dropout(p=0.3),
          nn.Linear(in_features, len(self.classes)),
      )
    else:
      self.model.classifier[1] = nn.Linear(in_features, len(self.classes))

    self.model.load_state_dict(state_dict, strict=True)
    self.model.to(self.device)
    self.model.eval()

    self.transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        ),
    ])

  def predict_image(self, image_source, top_k: int = 3) -> dict:
    try:
      img = Image.open(image_source).convert("RGB")
    except (UnidentifiedImageError, OSError, TypeError) as exc:
      raise ValueError(
          "تعذر قراءة الصورة؛ تأكدي من رفع ملف صورة صالح (JPG/PNG/WEBP)."
      ) from exc

    lighting_note = check_image_lighting(img)
    tensor = self.transform(img).unsqueeze(0).to(self.device)

    with torch.no_grad():
      probs = torch.softmax(self.model(tensor), dim=1)[0]
      top_probs, top_indices = torch.topk(
          probs, k=min(top_k, len(self.classes))
      )

    top_predictions = [
        {
            "label": self.classes[idx.item()],
            "confidence_pct": round(float(prob.item() * 100), 2),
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


def evaluate_batch_results(results_list: list[dict], lang: str = "ar") -> dict:
  total = len(results_list)
  fresh_count = sum(1 for r in results_list if r.get("is_fresh"))
  rotten_count = total - fresh_count

  enriched = []
  for item in results_list:
    conf = float(item.get("confidence_pct", 0.0))
    is_fresh = bool(item.get("is_fresh", False))

    if not is_fresh:
      action_level = (
          "استبعاد فوري / سماد عضوي (عالي الخطورة)"
          if lang == "ar"
          else "Immediate Discard / Compost (High Priority)"
      )
    elif conf >= 85.0:
      action_level = (
          "ممتاز وطازج (جاهز للاستخدام أو التخزين)"
          if lang == "ar"
          else "Fresh & Strong (Ready for Use or Storage)"
      )
    else:
      action_level = (
          "مقبول مع مراجعة بصرية (متوسط الثقة)"
          if lang == "ar"
          else "Acceptable with Visual Check (Moderate Confidence)"
      )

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


def generate_gradcam_overlay(
    model, input_tensor, pil_image: Image.Image
) -> Image.Image:
  was_training = model.training
  model.eval()
  gradients, activations = [], []
  target_layer = model.features[-1]

  fwd_handle = target_layer.register_forward_hook(
      lambda _, __, output: activations.append(output.detach())
  )
  bwd_handle = target_layer.register_full_backward_hook(
      lambda _, __, grad_output: gradients.append(grad_output[0].detach())
  )

  try:
    with torch.set_grad_enabled(True):
      inp = input_tensor.detach().requires_grad_(True)
      model.zero_grad(set_to_none=True)
      output = model(inp)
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
    if was_training:
      model.train()


class InspectionSession:

  def __init__(self, lang: str = "ar"):
    self.lang = lang
    self.records = []

  def add_result(self, filename: str, insight: dict, lang: Optional[str] = None):
    active_lang = lang or self.lang
    alt_uses = _pick_lang_list(insight.get("alternative_uses"), active_lang)
    self.records.append({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "filename": filename,
        "item_name": _pick_lang_text(insight.get("item_name"), active_lang),
        "status": _pick_lang_text(insight.get("status"), active_lang),
        "confidence_pct": insight.get("confidence_pct", 0.0),
        "shelf_life": _pick_lang_text(insight.get("shelf_life"), active_lang),
        "recommendation": _pick_lang_text(
            insight.get("recommendation"), active_lang
        ),
        "alternative_uses": " | ".join(str(x) for x in alt_uses if x),
        "compost_guidance": _pick_lang_text(
            insight.get("compost_guidance"), active_lang
        ),
        "lighting_note": _pick_lang_text(
            insight.get("lighting_note"), active_lang
        ),
        "warning": _pick_lang_text(insight.get("warning"), active_lang),
        "out_of_scope_alert": _pick_lang_text(
            insight.get("out_of_scope_alert"), active_lang
        ),
    })

  def to_dataframe(self) -> pd.DataFrame:
    return pd.DataFrame(self.records)

  def to_csv_bytes(self) -> bytes:
    return self.to_dataframe().to_csv(index=False).encode("utf-8-sig")

  def to_json_bytes(self) -> bytes:
    return json.dumps(self.records, ensure_ascii=False, indent=2).encode("utf-8")
