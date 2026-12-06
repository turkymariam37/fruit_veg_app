from datetime import datetime
from PIL import Image
from smart_engine import FreshnessClassifier
import streamlit as st

st.set_page_config(
    page_title="Food Quality Grading Assistant",
    page_icon="🥗",
    layout="wide",
)

TEXTS = {
    "ar": {
        "dir": "rtl",
        "align": "right",
        "page_title": "🥗 نظام تصنيف الفواكه والخضروات الذكي",
        "caption": "نموذج MobileNetV2 بدقة تحقق 97.41% مع توصيات التخزين والاستخدام",
        "lang_label": "اللغة / Language",
        "sidebar_header": "⚙️ إعدادات الفحص",
        "min_conf_label": "حد الثقة الأدنى (%)",
        "tab_single": "🔍 فحص مفرد",
        "tab_compare": "⚖️ مقارنة بين صورتين",
        "input_mode_label": "طريقة إدخال الصورة",
        "mode_upload": "📁 رفع صورة",
        "mode_camera": "📷 الكاميرا المباشرة",
        "upload_label": "ارفعي صورة فاكهة أو خضار",
        "camera_label": "صوّري الفاكهة أو الخضار بالكاميرا",
        "uploaded_caption": "الصورة المرفوعة",
        "result_prefix": "النتيجة",
        "conf_label": "نسبة الثقة",
        "low_conf_warning": (
            "نسبة الثقة ({conf}%) أقل من الحد الأدنى المحدد ({min_conf}%)؛ يُنصح"
            " بمراجعة الصورة أو تجربة صورة أوضح."
        ),
        "cross_contam_alert": (
            "⚠️ **تنبيه سلامة غذائية وتلوث متقاطع:** الثمرة تبدو تالفة أو عليها"
            " علامات فساد. يُنصح بفصلها فوراً عن باقي الفواكه والخضروات في"
            " السلة أو الثلاجة لأن العفن والجراثيم تنتقل بسرعة إلى الثمار"
            " السليمة المجاورة."
        ),
        "shopping_title": "🛒 مساعد التسوق الذكي",
        "shop_buy_now": (
            "🟢 **قرار التسوق: اشتريها الآن** — المنتج طازج وجاهز للشراء أو"
            " الاستهلاك."
        ),
        "shop_check_closer": (
            "🟡 **قرار التسوق: افحصها عن قرب** — تبدو طازجة لكن نسبة الثقة"
            " متوسطة؛ يُفضل فحصها بصرياً أو تجربة صورة أوضح."
        ),
        "shop_skip": (
            "🔴 **قرار التسوق: بلاش منها** — المنتج تالف أو غير طازج ولا يُنصح"
            " بشرائه أو تناوله."
        ),
        "top3_title": "أعلى 3 توقعات",
        "details_title": "تفاصيل وتوصيات المنتج",
        "status_label": "الحالة",
        "fresh_text": "طازج (Fresh)",
        "rotten_text": "تالف / غير طازج (Rotten)",
        "empty_list": "لا توجد عناصر إضافية متاحة حاليًا.",
        "history_title": "📋 سجل الفحوصات في الجلسة الحالية",
        "clear_history_btn": "🗑️ مسح السجل",
        "empty_history": "لم يتم فحص أي صور بعد في هذه الجلسة.",
        "col_time": "الوقت",
        "col_label": "التصنيف",
        "col_status": "الحالة",
        "col_conf": "نسبة الثقة (%)",
        "compare_intro": (
            "ارفعي صورتين (مثل: قبل وبعد، أو عينتين مختلفتين) لمقارنة الحالة"
            " ونسبة الثقة بينهما."
        ),
        "compare_img1": "الصورة الأولى (قبل / عينة 1)",
        "compare_img2": "الصورة الثانية (بعد / عينة 2)",
        "compare_table_title": "📊 ملخص المقارنة",
        "cmp_col_slot": "العينة",
        "cmp_col_label": "التصنيف",
        "cmp_col_status": "الحالة",
        "cmp_col_conf": "نسبة الثقة (%)",
        "slot_1": "الصورة 1",
        "slot_2": "الصورة 2",
        "field_labels": {
            "raw_label": "التصنيف الخام",
            "item_name": "اسم الصنف",
            "status": "حالة المنتج",
            "confidence_pct": "نسبة الثقة (%)",
            "shelf_life": "مدة الصلاحية",
            "recommendation": "التوصية",
            "storage_tips": "نصائح التخزين",
            "alternative_uses": "استخدامات بديلة",
            "compost_guidance": "إرشادات التسميد",
        },
    },
    "en": {
        "dir": "ltr",
        "align": "left",
        "page_title": "🥗 Smart Fruit & Vegetable Quality Grading System",
        "caption": "MobileNetV2 model with 97.41% validation accuracy, freshness & usage guidance",
        "lang_label": "Language / اللغة",
        "sidebar_header": "⚙️ Inspection Settings",
        "min_conf_label": "Minimum Confidence Threshold (%)",
        "tab_single": "🔍 Single Inspection",
        "tab_compare": "⚖️ Two-Image Comparison",
        "input_mode_label": "Image Input Mode",
        "mode_upload": "📁 Upload Image",
        "mode_camera": "📷 Live Camera",
        "upload_label": "Upload a fruit or vegetable image",
        "camera_label": "Capture a fruit or vegetable with your camera",
        "uploaded_caption": "Uploaded Image",
        "result_prefix": "Result",
        "conf_label": "Confidence",
        "low_conf_warning": (
            "Confidence ({conf}%) is below the selected threshold ({min_conf}%);"
            " please review the image or try a clearer photo."
        ),
        "cross_contam_alert": (
            "⚠️ **Food Safety & Cross-Contamination Alert:** This item shows"
            " signs of spoilage/rot. Isolate it immediately from nearby produce"
            " in baskets or refrigerators, as mold and spoilage organisms spread"
            " rapidly to healthy items."
        ),
        "shopping_title": "🛒 Smart Shopping Assistant",
        "shop_buy_now": (
            "🟢 **Shopping Decision: Buy Now** — The produce appears fresh and"
            " suitable for purchase or consumption."
        ),
        "shop_check_closer": (
            "🟡 **Shopping Decision: Inspect Closer** — Likely fresh, but"
            " confidence is below threshold; check closely or try a clearer photo."
        ),
        "shop_skip": (
            "🔴 **Shopping Decision: Skip It** — The item appears spoiled or"
            " rotten and is not recommended for purchase or eating."
        ),
        "top3_title": "Top 3 Predictions",
        "details_title": "Product Details & Recommendations",
        "status_label": "Status",
        "fresh_text": "Fresh",
        "rotten_text": "Rotten / Spoiled",
        "empty_list": "No additional items available.",
        "history_title": "📋 Session Inspection History",
        "clear_history_btn": "🗑️ Clear History",
        "empty_history": "No images have been inspected in this session yet.",
        "col_time": "Time",
        "col_label": "Prediction",
        "col_status": "Status",
        "col_conf": "Confidence (%)",
        "compare_intro": (
            "Upload two images (e.g., before & after, or two samples) to compare"
            " freshness status and confidence."
        ),
        "compare_img1": "First Image (Before / Sample 1)",
        "compare_img2": "Second Image (After / Sample 2)",
        "compare_table_title": "📊 Comparison Summary",
        "cmp_col_slot": "Sample",
        "cmp_col_label": "Prediction",
        "cmp_col_status": "Status",
        "cmp_col_conf": "Confidence (%)",
        "slot_1": "Image 1",
        "slot_2": "Image 2",
        "field_labels": {
            "raw_label": "Raw Label",
            "item_name": "Item Name",
            "status": "Product Status",
            "confidence_pct": "Confidence (%)",
            "shelf_life": "Shelf Life",
            "recommendation": "Recommendation",
            "storage_tips": "Storage Tips",
            "alternative_uses": "Alternative Uses",
            "compost_guidance": "Compost Guidance",
        },
    },
}


def apply_direction(lang: str):
  t = TEXTS[lang]
  st.markdown(
      f"""
      <style>
          .stApp {{
              direction: {t["dir"]};
              text-align: {t["align"]};
          }}
          [data-testid="stSidebar"] {{
              direction: {t["dir"]};
              text-align: {t["align"]};
          }}
      </style>
      """,
      unsafe_allow_html=True,
  )


def render_value(value, t: dict):
  if isinstance(value, list):
    if len(value) == 0:
      st.caption(t["empty_list"])
    else:
      for item in value:
        if isinstance(item, dict):
          st.json(item)
        else:
          st.write(f"• {item}")
  elif isinstance(value, dict):
    st.json(value)
  else:
    st.write(value)


def render_shopping_assistant(is_fresh, conf: float, min_conf: float, t: dict):
  st.markdown(f"**{t['shopping_title']}**")
  if is_fresh is False:
    st.error(t["shop_skip"])
  elif is_fresh is True and conf >= min_conf:
    st.success(t["shop_buy_now"])
  else:
    st.info(t["shop_check_closer"])


def format_status(is_fresh, t: dict) -> str:
  if is_fresh is True:
    return t["fresh_text"]
  if is_fresh is False:
    return t["rotten_text"]
  return "-"


@st.cache_resource
def get_classifier(min_conf: float = 65.0):
  return FreshnessClassifier(
      model_path="best_fruit_veg_20_model.pth",
      classes_path="classes.json",
      min_confidence_pct=min_conf,
  )


if "inspection_history" not in st.session_state:
  st.session_state["inspection_history"] = []

if "last_logged_file_id" not in st.session_state:
  st.session_state["last_logged_file_id"] = None

with st.sidebar:
  lang_choice = st.radio(
      "اللغة / Language",
      options=["ar", "en"],
      format_func=lambda x: "العربية" if x == "ar" else "English",
      horizontal=True,
  )
  t = TEXTS[lang_choice]
  apply_direction(lang_choice)

  st.divider()
  st.header(t["sidebar_header"])
  min_conf = st.slider(t["min_conf_label"], 30, 95, 65, step=5)

st.title(t["page_title"])
st.caption(t["caption"])

classifier = get_classifier(min_conf=float(min_conf))

tab1, tab2 = st.tabs([t["tab_single"], t["tab_compare"]])

with tab1:
  input_mode = st.radio(
      t["input_mode_label"],
      options=["upload", "camera"],
      format_func=lambda x: (
          t["mode_upload"] if x == "upload" else t["mode_camera"]
      ),
      horizontal=True,
  )

  if input_mode == "upload":
    image_source = st.file_uploader(
        t["upload_label"], type=["jpg", "jpeg", "png", "webp"], key="single_upload"
    )
  else:
    image_source = st.camera_input(t["camera_label"], key="single_camera")

  if image_source is not None:
    try:
      result = classifier.predict_image(image_source, top_k=3)
    except ValueError as e:
      st.error(str(e))
      st.stop()

    best = result["top_predictions"][0]
    conf = best["confidence_pct"]
    is_fresh = result.get("is_fresh")
    status_text = format_status(is_fresh, t)

    source_name = getattr(image_source, "name", "camera_capture")
    source_size = getattr(image_source, "size", 0)
    file_token = (
        f"{input_mode}_{source_name}_{source_size}_{best['label']}_{conf}"
    )
    if st.session_state["last_logged_file_id"] != file_token:
      st.session_state["inspection_history"].insert(
          0,
          {
              "time": datetime.now().strftime("%H:%M:%S"),
              "label": best["label"],
              "status": status_text,
              "confidence": conf,
          },
      )
      st.session_state["last_logged_file_id"] = file_token

    col1, col2 = st.columns([1, 1.3])

    with col1:
      st.image(
          result["pil_image"], caption=t["uploaded_caption"], width="stretch"
      )
      if result.get("lighting_note"):
        st.warning(result["lighting_note"])

    with col2:
      st.subheader(f"{t['result_prefix']}: {best['label']}")
      st.metric(t["conf_label"], f"{conf}%")

      render_shopping_assistant(is_fresh, conf, float(min_conf), t)

      if conf < min_conf:
        st.warning(
            t["low_conf_warning"].format(conf=conf, min_conf=min_conf)
        )

      if is_fresh is False:
        st.error(t["cross_contam_alert"])

      with st.expander(t["top3_title"], expanded=True):
        for item in result["top_predictions"]:
          st.write(f"• **{item['label']}** — {item['confidence_pct']}%")

      with st.expander(t["details_title"], expanded=True):
        hidden_keys = {
            "pil_image",
            "input_tensor",
            "top_predictions",
            "lighting_note",
        }
        details = {
            k: v
            for k, v in result.items()
            if k not in hidden_keys and v is not None
        }

        if "is_fresh" in details:
          st.write(f"**{t['status_label']}:** {status_text}")

        field_labels = t["field_labels"]
        for key, value in details.items():
          if key == "is_fresh":
            continue
          label = field_labels.get(key, key.replace("_", " ").title())
          if isinstance(value, (dict, list)):
            st.write(f"**{label}:**")
            render_value(value, t)
          else:
            st.write(f"**{label}:** {value}")

  st.divider()
  hist_col1, hist_col2 = st.columns([5, 1])
  with hist_col1:
    st.subheader(t["history_title"])
  with hist_col2:
    if st.button(t["clear_history_btn"], use_container_width=True):
      st.session_state["inspection_history"] = []
      st.session_state["last_logged_file_id"] = None
      st.rerun()

  if st.session_state["inspection_history"]:
    formatted_history = [
        {
            t["col_time"]: row["time"],
            t["col_label"]: row["label"],
            t["col_status"]: row["status"],
            t["col_conf"]: row["confidence"],
        }
        for row in st.session_state["inspection_history"]
    ]
    st.dataframe(formatted_history, use_container_width=True, hide_index=True)
  else:
    st.caption(t["empty_history"])

with tab2:
  st.write(t["compare_intro"])
  c1, c2 = st.columns(2)

  with c1:
    cmp_file1 = st.file_uploader(
        t["compare_img1"], type=["jpg", "jpeg", "png", "webp"], key="cmp_1"
    )
  with c2:
    cmp_file2 = st.file_uploader(
        t["compare_img2"], type=["jpg", "jpeg", "png", "webp"], key="cmp_2"
    )

  comparison_rows = []

  for slot_name, f_obj, col_box in [
      (t["slot_1"], cmp_file1, c1),
      (t["slot_2"], cmp_file2, c2),
  ]:
    if f_obj is not None:
      try:
        res = classifier.predict_image(f_obj, top_k=1)
      except ValueError as e:
        col_box.error(str(e))
        continue

      top1 = res["top_predictions"][0]
      st_txt = format_status(res.get("is_fresh"), t)
      with col_box:
        st.image(res["pil_image"], caption=slot_name, width="stretch")
        st.write(f"**{t['result_prefix']}:** {top1['label']}")
        st.write(f"**{t['status_label']}:** {st_txt}")
        st.write(f"**{t['conf_label']}:** {top1['confidence_pct']}%")

      comparison_rows.append({
          t["cmp_col_slot"]: slot_name,
          t["cmp_col_label"]: top1["label"],
          t["cmp_col_status"]: st_txt,
          t["cmp_col_conf"]: top1["confidence_pct"],
      })

  if comparison_rows:
    st.divider()
    st.subheader(t["compare_table_title"])
    st.dataframe(comparison_rows, use_container_width=True, hide_index=True)