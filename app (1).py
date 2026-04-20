import streamlit as st
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import plotly.graph_objects as go
import plotly.express as px
import json
import urllib.request
import cv2
import io

# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Image Classification Explorer",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .main-title {
        font-family: 'Space Mono', monospace;
        font-size: 2.4rem;
        font-weight: 700;
        color: #00f5a0;
        text-align: center;
        letter-spacing: -1px;
        margin-bottom: 0.2rem;
    }

    .sub-title {
        text-align: center;
        color: #a0aec0;
        font-size: 1rem;
        letter-spacing: 0.08em;
        margin-bottom: 2rem;
        text-transform: uppercase;
    }

    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #00f5a033;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin: 0.5rem 0;
    }

    .metric-label {
        font-family: 'Space Mono', monospace;
        font-size: 0.7rem;
        color: #718096;
        text-transform: uppercase;
        letter-spacing: 0.1em;
    }

    .metric-value {
        font-family: 'Space Mono', monospace;
        font-size: 1.8rem;
        font-weight: 700;
        color: #00f5a0;
    }

    .prediction-bar-container {
        margin: 0.4rem 0;
    }

    .pred-label {
        font-family: 'Space Mono', monospace;
        font-size: 0.75rem;
        color: #e2e8f0;
        margin-bottom: 2px;
        display: flex;
        justify-content: space-between;
    }

    .stButton>button {
        background: linear-gradient(135deg, #00f5a0, #00d9f5);
        color: #0d0d1a;
        font-family: 'Space Mono', monospace;
        font-weight: 700;
        font-size: 0.85rem;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1.2rem;
        width: 100%;
        letter-spacing: 0.05em;
        transition: opacity 0.2s;
    }

    .stButton>button:hover { opacity: 0.85; }

    .info-chip {
        display: inline-block;
        background: #00f5a022;
        color: #00f5a0;
        border: 1px solid #00f5a044;
        border-radius: 20px;
        padding: 2px 12px;
        font-size: 0.75rem;
        font-family: 'Space Mono', monospace;
        margin: 2px;
    }

    .section-header {
        font-family: 'Space Mono', monospace;
        font-size: 0.85rem;
        color: #00f5a0;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        border-bottom: 1px solid #00f5a033;
        padding-bottom: 6px;
        margin: 1.2rem 0 0.8rem 0;
    }

    .stTabs [data-baseweb="tab"] {
        font-family: 'Space Mono', monospace;
        font-size: 0.78rem;
        color: #718096;
    }

    .stTabs [aria-selected="true"] {
        color: #00f5a0 !important;
    }

    .stAlert {
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

# ─── Title ───────────────────────────────────────────────────────────────────────
st.markdown('<h1 class="main-title">🔬 Image Classification Explorer</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Deep Learning Inference · Grad-CAM · Confidence Analysis</p>', unsafe_allow_html=True)

# ─── ImageNet Labels ─────────────────────────────────────────────────────────────
@st.cache_data
def load_imagenet_labels():
    url = "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            labels = json.loads(response.read().decode())
        return labels
    except Exception:
        # Fallback: basic labels for demo
        return [f"class_{i}" for i in range(1000)]

# ─── Models ──────────────────────────────────────────────────────────────────────
MODEL_INFO = {
    "MobileNetV2": {
        "loader": lambda: models.mobilenet_v2(weights='IMAGENET1K_V1'),
        "last_conv": "features",
        "description": "Lightweight & fast · 3.4M params · Best for real-time",
        "color": "#00f5a0"
    },
    "EfficientNet-B0": {
        "loader": lambda: models.efficientnet_b0(weights='IMAGENET1K_V1'),
        "last_conv": "features",
        "description": "Balanced accuracy/speed · 5.3M params · State-of-the-art efficiency",
        "color": "#00d9f5"
    },
    "ResNet34": {
        "loader": lambda: models.resnet34(weights='IMAGENET1K_V1'),
        "last_conv": "layer4",
        "description": "Classic residual network · 21.8M params · Robust & reliable",
        "color": "#f5a623"
    },
    "DenseNet121": {
        "loader": lambda: models.densenet121(weights='IMAGENET1K_V1'),
        "last_conv": "features",
        "description": "Dense connections · 8M params · High feature reuse",
        "color": "#f56565"
    }
}

@st.cache_resource
def load_model(model_name):
    model = MODEL_INFO[model_name]["loader"]()
    model.eval()
    return model

# ─── Preprocessing ───────────────────────────────────────────────────────────────
def preprocess(image: Image.Image) -> torch.Tensor:
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    return transform(image).unsqueeze(0)

# ─── Inference ───────────────────────────────────────────────────────────────────
def run_inference(model, tensor, labels, topk=5):
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)[0]
    top_probs, top_idxs = torch.topk(probs, topk)
    results = [
        {"label": labels[i].replace("_", " ").title(), "prob": p.item(), "idx": i.item()}
        for p, i in zip(top_probs, top_idxs)
    ]
    return results, probs.numpy()

# ─── Grad-CAM ────────────────────────────────────────────────────────────────────
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None

        def forward_hook(m, inp, out):
            self.activations = out.detach()

        def backward_hook(m, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        target_layer.register_forward_hook(forward_hook)
        target_layer.register_full_backward_hook(backward_hook)

    def generate(self, tensor, class_idx):
        self.model.zero_grad()
        output = self.model(tensor)
        score = output[0, class_idx]
        score.backward()

        # Pool gradients over spatial dims
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = cam.squeeze().numpy()

        # Normalize
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        return cam

def get_target_layer(model, model_name):
    if model_name == "ResNet34":
        return model.layer4[-1].conv2
    elif model_name == "MobileNetV2":
        return model.features[-1][0]
    elif model_name == "EfficientNet-B0":
        return model.features[-1][0]
    elif model_name == "DenseNet121":
        return model.features.denseblock4.denselayer16.conv2
    return None

def overlay_gradcam(original_image: Image.Image, cam: np.ndarray):
    img_np = np.array(original_image.resize((224, 224)))
    cam_resized = cv2.resize(cam, (224, 224))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = (0.55 * img_np + 0.45 * heatmap).astype(np.uint8)
    return Image.fromarray(overlay), Image.fromarray(heatmap)

# ─── Confidence Chart ────────────────────────────────────────────────────────────
def plot_topk_bar(results, model_color):
    labels = [r["label"] for r in results][::-1]
    probs  = [r["prob"] * 100 for r in results][::-1]
    colors = [model_color if i == len(results) - 1 else "#2d3748" for i in range(len(results))]

    fig = go.Figure(go.Bar(
        x=probs, y=labels,
        orientation='h',
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{p:.1f}%" for p in probs],
        textposition='outside',
        textfont=dict(color='white', size=11, family='Space Mono')
    ))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white', family='DM Sans'),
        xaxis=dict(range=[0, max(probs) * 1.25], showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, tickfont=dict(size=11)),
        margin=dict(l=10, r=60, t=20, b=20),
        height=220,
        showlegend=False
    )
    return fig

# ─── Full Probability Distribution ───────────────────────────────────────────────
def plot_full_distribution(all_probs, top_idx, labels_list):
    top10_idx = np.argsort(all_probs)[-10:][::-1]
    top10_probs = all_probs[top10_idx] * 100
    top10_labels = [labels_list[i].replace("_", " ").title() for i in top10_idx]
    highlight = ['#00f5a0' if i == top_idx else '#2d3748' for i in top10_idx]

    fig = go.Figure(go.Bar(
        x=top10_labels, y=top10_probs,
        marker=dict(color=highlight),
        text=[f"{p:.2f}%" for p in top10_probs],
        textposition='outside',
        textfont=dict(color='white', size=10, family='Space Mono')
    ))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white', family='DM Sans'),
        xaxis=dict(tickangle=-35, showgrid=False),
        yaxis=dict(title='Confidence (%)', showgrid=True, gridcolor='#2d3748'),
        margin=dict(l=20, r=20, t=30, b=80),
        height=340
    )
    return fig

# ─── Multi-model Comparison ───────────────────────────────────────────────────────
def plot_model_comparison(comparison_data):
    model_names  = list(comparison_data.keys())
    top1_labels  = [comparison_data[m]["top1_label"] for m in model_names]
    top1_confs   = [comparison_data[m]["top1_conf"] * 100 for m in model_names]
    colors       = [MODEL_INFO[m]["color"] for m in model_names]

    fig = go.Figure(go.Bar(
        x=model_names, y=top1_confs,
        marker=dict(color=colors),
        text=[f"{c:.1f}%<br><sub>{l[:18]}</sub>" for c, l in zip(top1_confs, top1_labels)],
        textposition='outside',
        textfont=dict(color='white', size=10)
    ))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white', family='DM Sans'),
        yaxis=dict(title='Top-1 Confidence (%)', showgrid=True, gridcolor='#2d3748', range=[0, 115]),
        xaxis=dict(showgrid=False),
        margin=dict(l=20, r=20, t=20, b=20),
        height=300
    )
    return fig

# ─── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="section-header">Model Selection</div>', unsafe_allow_html=True)
    selected_model = st.selectbox("Primary Model", list(MODEL_INFO.keys()), index=0)
    st.markdown(f'<span class="info-chip">{MODEL_INFO[selected_model]["description"]}</span>', unsafe_allow_html=True)

    st.markdown('<div class="section-header">Options</div>', unsafe_allow_html=True)
    topk = st.slider("Top-K Predictions", 3, 10, 5)
    run_gradcam    = st.toggle("Enable Grad-CAM", value=True)
    compare_models = st.toggle("Multi-Model Comparison", value=False)

    if compare_models:
        compare_list = st.multiselect(
            "Models to Compare",
            [m for m in MODEL_INFO if m != selected_model],
            default=[m for m in MODEL_INFO if m != selected_model][:2]
        )
    else:
        compare_list = []

    st.markdown("---")
    st.markdown("""
    <div style="background:#0d1b2a;border:1px solid #00f5a033;border-radius:10px;padding:1rem;font-size:0.8rem;color:#a0aec0;">
    <b style="color:#00f5a0;">How to use:</b><br>
    1. Upload any image<br>
    2. Choose a model<br>
    3. See predictions + Grad-CAM<br>
    4. Compare across models<br><br>
    <b style="color:#00f5a0;">What is Grad-CAM?</b><br>
    Gradient-weighted Class Activation Maps highlight <i>which parts</i> of the image the model focused on to make its decision.
    </div>
    """, unsafe_allow_html=True)

# ─── Main Layout ─────────────────────────────────────────────────────────────────
labels = load_imagenet_labels()

upload_col, result_col = st.columns([1, 2], gap="large")

with upload_col:
    st.markdown('<div class="section-header">Input Image</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload JPG / PNG", type=["jpg", "jpeg", "png"])

    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, use_container_width=True, caption="Uploaded Image")

        # Stats
        w, h = image.size
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Image Info</div>
            <div style="color:#e2e8f0;font-size:0.85rem;margin-top:6px;">
                {w} × {h} px &nbsp;·&nbsp; {uploaded.type}
            </div>
        </div>
        """, unsafe_allow_html=True)

        classify_btn = st.button("🚀  Run Classification")
    else:
        st.info("👆 Upload an image to get started.")
        classify_btn = False

with result_col:
    if uploaded and classify_btn:
        tensor = preprocess(image)
        model  = load_model(selected_model)

        with st.spinner("Running inference…"):
            results, all_probs = run_inference(model, tensor, labels, topk=topk)

        top1 = results[0]
        top1_conf = top1["prob"]

        # ── Metric row
        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Top Prediction</div>
                <div style="color:#00f5a0;font-size:1rem;font-family:'Space Mono';font-weight:700;margin-top:4px;">{top1["label"][:20]}</div>
            </div>""", unsafe_allow_html=True)
        with m2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Confidence</div>
                <div class="metric-value">{top1_conf*100:.1f}%</div>
            </div>""", unsafe_allow_html=True)
        with m3:
            entropy = -np.sum(all_probs * np.log(all_probs + 1e-9))
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Entropy</div>
                <div class="metric-value">{entropy:.2f}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown('<div class="section-header">Results</div>', unsafe_allow_html=True)

        tab1, tab2, tab3 = st.tabs(["📊 Top-K Predictions", "🌡️ Grad-CAM", "📈 Full Distribution"])

        with tab1:
            fig = plot_topk_bar(results, MODEL_INFO[selected_model]["color"])
            st.plotly_chart(fig, use_container_width=True)

            for i, r in enumerate(results):
                medal = ["🥇", "🥈", "🥉"] + ["•"] * 10
                bar_w = int(r["prob"] * 200)
                st.markdown(f"""
                <div class="prediction-bar-container">
                    <div class="pred-label">
                        <span>{medal[i]} {r["label"]}</span>
                        <span style="color:#00f5a0">{r["prob"]*100:.2f}%</span>
                    </div>
                    <div style="height:5px;background:#2d3748;border-radius:3px;">
                        <div style="width:{r['prob']*100:.1f}%;height:100%;background:{MODEL_INFO[selected_model]['color']};border-radius:3px;"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        with tab2:
            if run_gradcam:
                target_layer = get_target_layer(model, selected_model)
                if target_layer:
                    with st.spinner("Generating Grad-CAM…"):
                        try:
                            gcam = GradCAM(model, target_layer)
                            cam  = gcam.generate(tensor.clone().requires_grad_(True), top1["idx"])
                            overlay_img, heatmap_img = overlay_gradcam(image, cam)

                            g1, g2, g3 = st.columns(3)
                            with g1:
                                st.image(image.resize((224, 224)), caption="Original", use_container_width=True)
                            with g2:
                                st.image(heatmap_img, caption="Activation Map", use_container_width=True)
                            with g3:
                                st.image(overlay_img, caption="Grad-CAM Overlay", use_container_width=True)

                            st.markdown("""
                            <div style="background:#0d1b2a;border:1px solid #00f5a033;border-radius:8px;padding:0.8rem 1rem;font-size:0.82rem;color:#a0aec0;margin-top:0.5rem;">
                            🔴 <b style="color:#f56565;">Red / Hot</b> regions = high model attention &nbsp;|&nbsp;
                            🔵 <b style="color:#63b3ed;">Blue / Cool</b> regions = low attention
                            </div>
                            """, unsafe_allow_html=True)
                        except Exception as e:
                            st.warning(f"Grad-CAM could not be computed for this layer. ({e})")
                else:
                    st.warning("Grad-CAM target layer not available for this model.")
            else:
                st.info("Enable Grad-CAM in the sidebar to see activation maps.")

        with tab3:
            fig_full = plot_full_distribution(all_probs, top1["idx"], labels)
            st.plotly_chart(fig_full, use_container_width=True)
            st.caption("Top-10 class probabilities. Green bar = predicted class.")

        # ── Multi-model Comparison
        if compare_models and compare_list:
            st.markdown('<div class="section-header">Multi-Model Comparison</div>', unsafe_allow_html=True)
            comparison_data = {selected_model: {"top1_label": top1["label"], "top1_conf": top1["prob"]}}

            with st.spinner("Running comparison models…"):
                for mname in compare_list:
                    m = load_model(mname)
                    res, _ = run_inference(m, tensor, labels, topk=1)
                    comparison_data[mname] = {"top1_label": res[0]["label"], "top1_conf": res[0]["prob"]}

            fig_cmp = plot_model_comparison(comparison_data)
            st.plotly_chart(fig_cmp, use_container_width=True)

            # Table
            rows = ""
            for mname, data in comparison_data.items():
                agree = "✅" if data["top1_label"] == top1["label"] else "❌"
                rows += f"<tr><td style='color:{MODEL_INFO[mname]['color']}'>{mname}</td><td>{data['top1_label']}</td><td style='color:#00f5a0'>{data['top1_conf']*100:.1f}%</td><td>{agree}</td></tr>"

            st.markdown(f"""
            <table style="width:100%;border-collapse:collapse;font-size:0.82rem;font-family:'DM Sans';">
            <thead><tr style="color:#718096;border-bottom:1px solid #2d3748;">
                <th align="left" style="padding:6px">Model</th>
                <th align="left" style="padding:6px">Top Prediction</th>
                <th align="left" style="padding:6px">Confidence</th>
                <th align="left" style="padding:6px">Agrees?</th>
            </tr></thead>
            <tbody>{rows}</tbody>
            </table>
            """, unsafe_allow_html=True)

    elif uploaded and not classify_btn:
        st.markdown('<div class="section-header">Ready to classify</div>', unsafe_allow_html=True)
        st.markdown("Press **Run Classification** to analyse your image.")
    else:
        st.markdown('<div class="section-header">Output will appear here</div>', unsafe_allow_html=True)
        st.markdown("Upload an image and press Run Classification.")

# ─── Learn Section ───────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("## 📚 Deep Learning Concepts")

c1, c2, c3, c4 = st.tabs(["🧠 Classification", "🌡️ Grad-CAM", "📐 Model Architectures", "⚙️ How It Works"])

with c1:
    st.markdown("""
    ### Image Classification
    Image classification is the task of assigning a label (from a fixed set of categories) to an input image.

    Modern classifiers are trained on **ImageNet** — 1.2 million images across 1,000 classes.

    | Metric | Meaning |
    |--------|---------|
    | **Top-1 Accuracy** | Is the correct class the #1 prediction? |
    | **Top-5 Accuracy** | Is the correct class in the top 5? |
    | **Confidence** | Softmax probability of the predicted class |
    | **Entropy** | Uncertainty measure — high entropy = the model is unsure |
    """)

with c2:
    st.markdown("""
    ### Gradient-weighted Class Activation Mapping (Grad-CAM)
    Grad-CAM is an **explainability technique** that answers: *"Where did the model look to make this decision?"*

    **Algorithm:**
    1. Run a forward pass through the model
    2. Compute gradients of the class score w.r.t. the last conv layer activations
    3. Globally average-pool the gradients (importance weights)
    4. Weighted sum of activations → class activation map
    5. Resize to input image dimensions and overlay

    > Selvaraju et al., 2017 — *"Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization"*
    """)

with c3:
    st.markdown("""
    ### Model Architectures Used

    | Model | Params | Top-1 ImageNet | Key Innovation |
    |-------|--------|---------------|----------------|
    | **MobileNetV2** | 3.4M | 71.9% | Depthwise separable convs, inverted residuals |
    | **EfficientNet-B0** | 5.3M | 77.1% | Compound scaling (depth + width + resolution) |
    | **ResNet34** | 21.8M | 73.3% | Skip connections (residual learning) |
    | **DenseNet121** | 8.0M | 74.4% | Dense connections (each layer connects to all previous) |

    Smaller models = faster but less accurate. EfficientNet is the sweet spot for accuracy/efficiency.
    """)

with c4:
    st.markdown("""
    ### Technical Pipeline

    ```
    Input Image (any size)
         ↓
    Resize → 256×256 → CenterCrop → 224×224
         ↓
    Normalize (ImageNet mean/std)
         ↓
    Forward Pass through CNN backbone
         ↓
    Softmax → 1000-class probability vector
         ↓
    Top-K extraction + Grad-CAM overlay
    ```

    **Framework:** PyTorch · **Pretrained on:** ImageNet-1K · **Visualization:** Plotly + Matplotlib
    """)

with st.expander("ℹ️ About This Project"):
    st.markdown("""
    ### Image Classification Explorer — Deep Learning Virtual Lab

    **Objective:** Interactive exploration of image classification using state-of-the-art CNN models.

    **Features:**
    - Real-time inference on any uploaded image
    - Top-K confidence predictions with visual breakdown
    - Grad-CAM explainability heatmaps
    - Multi-model comparison (run 4 models simultaneously)
    - Full probability distribution across all 1000 classes
    - Entropy-based uncertainty estimation

    **Technologies:** PyTorch · Streamlit · Plotly · OpenCV · torchvision

    **Models:** MobileNetV2, EfficientNet-B0, ResNet34, DenseNet121 (all ImageNet pretrained)
    """)
