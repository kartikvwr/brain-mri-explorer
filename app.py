import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError

from train import BrainNet, CLASSES, SIZE, pixels

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
NAMES = ["Glioma", "Meningioma", "No tumor", "Pituitary tumor"]
st.set_page_config(page_title="BRISC MRI Explorer", layout="wide")
st.title("Brain MRI Explorer")
st.caption("Four-class prediction and tumor segmentation on 2D T1 MRI slices · Research portfolio demo")


@st.cache_resource
def load_model():
    net = BrainNet()
    net.load_state_dict(torch.load(ART / "model.pt", map_location="cpu", weights_only=True))
    return net.eval()


def overlay(image, mask):
    canvas = image.convert("RGB")
    layer = Image.new("RGB", canvas.size, "#00bfae")
    alpha = mask.resize(canvas.size, Image.Resampling.NEAREST).point(lambda p: round(.48*p))
    return Image.composite(layer, canvas, alpha)


if not (ART / "model.pt").is_file():
    st.info("Place the trained model.pt in the artifacts folder to enable inference.")
    st.stop()

evaluate, inspect = st.tabs(["Held-out results", "Inspect a slice"])
with inspect:
    upload = st.file_uploader("Upload a de-identified T1 slice to run inference", type=["jpg","jpeg","png"])
    if upload is not None:
        try:
            with Image.open(upload) as raw:
                if raw.width*raw.height > 16_000_000:
                    raise ValueError("Use an image smaller than 16 megapixels.")
                image = raw.convert("L")
        except (ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError) as err:
            st.error(f"Could not read this slice. {err}")
            st.stop()
        with torch.inference_mode():
            data = torch.from_numpy(pixels(image).copy()).float()[None,None]/255
            logits, seg = load_model()(data)
            probabilities = logits.softmax(1)[0].numpy()
            mask = Image.fromarray((seg[0,0].numpy()>0).astype("uint8")*255)
        a,b,c = st.columns(3)
        a.metric("Predicted class", NAMES[int(probabilities.argmax())])
        b.metric("Top class score", f"{probabilities.max():.1%}")
        c.metric("Predicted mask area", f"{np.asarray(mask).mean()/255:.1%} of frame")
        panels = st.columns(2)
        panels[0].image(image, caption="Input slice")
        panels[1].image(overlay(image,mask), caption="Predicted tumor region")
        st.bar_chart(pd.DataFrame({"Class score": probabilities}, index=NAMES),horizontal=True)
        buf=io.BytesIO()
        mask.save(buf,format="PNG")
        st.download_button("Download predicted mask (128 × 128)",buf.getvalue(),"predicted_mask.png","image/png")
        st.caption("Scores are uncalibrated. This slice-level demonstration is for research and is unsuitable for diagnosis.")

with evaluate:
    if (ART / "metrics.json").exists():
        m=json.loads((ART/"metrics.json").read_text())
        st.subheader(f"Evaluation on {m['test']:,} held-out slices")
        cols=st.columns(4)
        for col,label,value in zip(cols,["Accuracy","Macro F1","Tumor-slice Dice","Tumor-slice IoU"],
                                   [m["classification"]["accuracy"],m["classification"]["macro avg"]["f1-score"],m["positive_slice_dice"],m["positive_slice_iou"]]):
            col.metric(label,f"{value:.3f}")
        st.caption(f"Mask overlap averaged over {m['positive_slices']} slices with nonempty reference masks.")
        st.subheader("Confusion matrix")
        st.caption("Rows show reference classes. Columns show predictions.")
        st.dataframe(pd.DataFrame(m["confusion_matrix"],index=NAMES,columns=NAMES))
        st.subheader("Validation by epoch")
        st.line_chart(pd.DataFrame(m["history"]).set_index("epoch")[["macro_f1","dice"]])
        st.caption("The dataset does not provide patient identifiers for confirming patient-independent splits.")
