from pathlib import Path
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from pyvis.network import Network
import textwrap

# ==========================================================
# BRANDING & REPORT METADATA
# ==========================================================
LAB_NAME = "Neotech World Lab"
TEST_NAME = "MyWellnessMap – Liability Threshold Model (Beta1.9)"

PATIENT_NAME = "Mr. Majeed"      # <-- EDIT
SAMPLE_ID = "Data Shared"            # <-- EDIT

HEADER_COLOR = "#2C3E50"
ACCENT_COLOR = "#3498DB"

# ==========================================================
# CONFIGURATION
# ==========================================================
INPUT_DIR = Path(".")
OUTPUT_DIR = Path("output")

FIGSIZE = (28, 28)
DPI = 300
FONT_SIZE = 7

# ==========================================================
# COLOR SYSTEM
# ==========================================================
COLORS = {
    "gene": "#3498DB",
    "pathway": "#9B59B6",
    "risk": "#E74C3C",
    "intermediate": "#F39C12",
    "normal": "#95A5A6"
}

CONDITION_CATEGORY_COLORS = {
    "Cardiometabolic": "#E74C3C",
    "Immune & Inflammation": "#9B59B6",
    "Neurobehavioral": "#3498DB",
    "Skin & Aging": "#E91E63",
    "Musculoskeletal": "#607D8B",
    "Detox & Metabolism": "#00BCD4",
    "Other": "#95A5A6"
}

# ==========================================================
# CONDITION CATEGORY KEYWORDS
# ==========================================================
CONDITION_CATEGORY_MAP = {
    "cholesterol": "Cardiometabolic",
    "lipid": "Cardiometabolic",
    "hypertension": "Cardiometabolic",
    "diabetes": "Cardiometabolic",
    "inflammation": "Immune & Inflammation",
    "autoimmune": "Immune & Inflammation",
    "sleep": "Neurobehavioral",
    "appetite": "Neurobehavioral",
    "skin": "Skin & Aging",
    "aging": "Skin & Aging",
    "bone": "Musculoskeletal",
    "muscle": "Musculoskeletal",
    "drug": "Detox & Metabolism",
    "detox": "Detox & Metabolism"
}

# ==========================================================
# UTILITY FUNCTIONS
# ==========================================================
def clean_text(x):
    if pd.isna(x):
        return None
    return str(x).strip()

def normalize_risk(x):
    try:
        x = int(x)
    except Exception:
        return 0, "normal"
    if x == 2:
        return 2, "risk"
    if x == 1:
        return 1, "intermediate"
    return 0, "normal"

def split_gene_cluster(gene):
    if gene and "-" in gene:
        return [g.strip() for g in gene.split("-") if g.strip()]
    return [gene] if gene else []

def wrap_label(label, width=18):
    return "\n".join(textwrap.wrap(label, width))

def classify_condition_category(condition):
    if not condition:
        return "Other"
    name = condition.lower()
    for key, cat in CONDITION_CATEGORY_MAP.items():
        if key in name:
            return cat
    return "Other"

def classify_condition_sensitivity(G, condition):
    score = 0
    gene_count = 0
    for nbr in G.neighbors(condition):
        weight = G.get_edge_data(nbr, condition).get("weight", 0)
        score += weight
        if weight > 0:  # Only count genes that contribute risk
            gene_count += 1
    
    # Calculate average risk per gene to avoid bias
    if gene_count > 0:
        avg_score = score / gene_count
    else:
        avg_score = 0
    
    # Adjusted thresholds for average scoring
    if avg_score >= 1.5:  # High: mostly risk variants
        return "High genetic sensitivity", round(avg_score, 2)
    elif avg_score >= 0.75:  # Moderate: mix of risk variants
        return "Moderate genetic sensitivity", round(avg_score, 2)
    return "Low genetic sensitivity", round(avg_score, 2)

def node_tooltip(node, ntype, category=None, sensitivity=None, score=None):
    if ntype == "disease":
        return (
            f"<div style='font-family:Arial,sans-serif;padding:8px;'>"
            f"<b style='color:#2C3E50;font-size:16px;'>{node}</b><br><br>"
            f"<b>Category:</b> {category}<br>"
            f"<b>Genetic Sensitivity:</b> <span style='color:#E74C3C;'>{sensitivity}</span><br>"
            f"<b>Liability Score:</b> {score}<br><br>"
            f"<i style='color:#7F8C8D;font-size:12px;'>Genetic tendency, not a diagnosis.</i>"
            f"</div>"
        )
    if ntype == "pathway":
        return (
            f"<div style='font-family:Arial,sans-serif;padding:8px;'>"
            f"<b style='color:#9B59B6;font-size:16px;'>{node}</b><br><br>"
            f"<span style='color:#7F8C8D;'>Biological system pathway</span>"
            f"</div>"
        )
    return (
        f"<div style='font-family:Arial,sans-serif;padding:8px;'>"
        f"<b style='color:#3498DB;font-size:16px;'>{node}</b><br><br>"
        f"<span style='color:#7F8C8D;'>Genetic influence marker</span>"
        f"</div>"
    )

# ==========================================================
# INPUT FILE (ENCODING SAFE)
# ==========================================================
files = list(INPUT_DIR.glob("*.csv")) + list(INPUT_DIR.glob("*.xlsx"))
if len(files) != 1:
    raise RuntimeError("Please keep exactly ONE input file")

input_file = files[0]

if input_file.suffix.lower() == ".csv":
    try:
        df = pd.read_csv(input_file, encoding="utf-8", engine="python")
    except UnicodeDecodeError:
        df = pd.read_csv(input_file, encoding="cp1252", engine="python")
else:
    df = pd.read_excel(input_file)

# ==========================================================
# LOAD & NORMALIZE DATA
# ==========================================================
df.columns = [c.lower().strip() for c in df.columns]

df["condition"] = df["condition name"].apply(clean_text)
df["gene"] = df["genes"].apply(clean_text)
df["pathway"] = df["pathway"].apply(clean_text)

risk_parsed = df["risk"].apply(normalize_risk)
df["risk_weight"] = risk_parsed.apply(lambda x: x[0])
df["risk_label"] = risk_parsed.apply(lambda x: x[1])

# ==========================================================
# BUILD GRAPH
# ==========================================================
G = nx.Graph()

for _, row in df.iterrows():
    if not row["condition"] or not row["pathway"]:
        continue
    category = classify_condition_category(row["condition"])
    G.add_node(row["condition"], type="disease", category=category)
    G.add_node(row["pathway"], type="pathway")
    for gene in split_gene_cluster(row["gene"]):
        G.add_node(gene, type="gene")
        G.add_edge(gene, row["pathway"])
        G.add_edge(
            gene, row["condition"],
            weight=row["risk_weight"],
            risk=row["risk_label"]
        )

# ==========================================================
# CONDITION SENSITIVITY
# ==========================================================
high_sensitivity = []
moderate_sensitivity = []
low_sensitivity = []

for n, attr in G.nodes(data=True):
    if attr.get("type") == "disease":
        sens, score = classify_condition_sensitivity(G, n)
        G.nodes[n]["sensitivity"] = sens
        G.nodes[n]["liability_score"] = score
        
        if sens == "High genetic sensitivity":
            high_sensitivity.append((n, score))
        elif sens == "Moderate genetic sensitivity":
            moderate_sensitivity.append((n, score))
        else:
            low_sensitivity.append((n, score))

# Sort by score
high_sensitivity.sort(key=lambda x: x[1], reverse=True)
moderate_sensitivity.sort(key=lambda x: x[1], reverse=True)
low_sensitivity.sort(key=lambda x: x[1], reverse=True)

# ==========================================================
# STATIC IMAGE
# ==========================================================
pos = nx.spring_layout(G, seed=42)
plt.figure(figsize=FIGSIZE)
plt.title(
    f"{TEST_NAME}\n{LAB_NAME}\nPatient: {PATIENT_NAME} | Sample ID: {SAMPLE_ID}",
    fontsize=14,
    color=HEADER_COLOR
)

node_colors, node_sizes, labels = [], [], {}
for n, attr in G.nodes(data=True):
    node_colors.append(
        CONDITION_CATEGORY_COLORS[attr["category"]]
        if attr["type"] == "disease"
        else COLORS[attr["type"]]
    )
    node_sizes.append(900 if attr["type"] == "pathway" else 500)
    labels[n] = wrap_label(n)

edge_colors = [COLORS[e.get("risk", "normal")] for _, _, e in G.edges(data=True)]

nx.draw(
    G, pos,
    labels=labels,
    node_color=node_colors,
    node_size=node_sizes,
    edge_color=edge_colors,
    font_size=FONT_SIZE
)

OUTPUT_DIR.mkdir(exist_ok=True)
plt.savefig(OUTPUT_DIR / "network.png", dpi=DPI, bbox_inches="tight")
plt.close()

# ==========================================================
# INTERACTIVE HTML
# ==========================================================
net = Network(height="1000px", width="100%", bgcolor="#F8F9FA", notebook=False)

for n, attr in G.nodes(data=True):
    net.add_node(
        n,
        label=n,
        color=(
            CONDITION_CATEGORY_COLORS[attr["category"]]
            if attr["type"] == "disease"
            else COLORS[attr["type"]]
        ),
        shape="dot" if attr["type"] == "gene"
        else "box" if attr["type"] == "pathway"
        else "diamond",
        title=node_tooltip(
            n,
            attr["type"],
            attr.get("category"),
            attr.get("sensitivity"),
            attr.get("liability_score")
        )
    )

for u, v, attr in G.edges(data=True):
    net.add_edge(
        u, v,
        color=COLORS[attr.get("risk", "normal")],
        width=1 + attr.get("weight", 0)
    )

html_path = OUTPUT_DIR / "network.html"
net.write_html(str(html_path), open_browser=False)

# ==========================================================
# ENHANCED MODERN DASHBOARD
# ==========================================================
legend_and_dashboard = f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    .dashboard {{
        position: fixed;
        top: 0;
        left: 0;
        width: 380px;
        height: 100vh;
        background: linear-gradient(180deg, #ffffff 0%, #f8f9fa 100%);
        box-shadow: 4px 0 20px rgba(0,0,0,0.08);
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        font-size: 14px;
        z-index: 9999;
        overflow-y: auto;
        overflow-x: hidden;
    }}
    
    .dashboard::-webkit-scrollbar {{
        width: 6px;
    }}
    
    .dashboard::-webkit-scrollbar-track {{
        background: #f1f1f1;
    }}
    
    .dashboard::-webkit-scrollbar-thumb {{
        background: #bbb;
        border-radius: 3px;
    }}
    
    .dashboard::-webkit-scrollbar-thumb:hover {{
        background: #999;
    }}
    
    .header {{
        background: linear-gradient(135deg, {HEADER_COLOR} 0%, {ACCENT_COLOR} 100%);
        color: white;
        padding: 24px 20px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
    }}
    
    .lab-name {{
        font-size: 22px;
        font-weight: 700;
        letter-spacing: -0.5px;
        margin-bottom: 6px;
    }}
    
    .test-name {{
        font-size: 13px;
        font-weight: 400;
        opacity: 0.95;
        line-height: 1.4;
    }}
    
    .patient-info {{
        background: white;
        margin: 16px;
        padding: 16px;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        border-left: 4px solid {ACCENT_COLOR};
    }}
    
    .patient-info .row {{
        display: flex;
        justify-content: space-between;
        margin-bottom: 8px;
    }}
    
    .patient-info .row:last-child {{
        margin-bottom: 0;
    }}
    
    .patient-info .label {{
        color: #7F8C8D;
        font-weight: 500;
        font-size: 12px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }}
    
    .patient-info .value {{
        color: {HEADER_COLOR};
        font-weight: 600;
        font-size: 14px;
    }}
    
    .search-box {{
        margin: 16px;
        position: relative;
    }}
    
    .search-box input {{
        width: 100%;
        padding: 12px 16px 12px 40px;
        border: 2px solid #E8E8E8;
        border-radius: 10px;
        font-size: 14px;
        font-family: 'Inter', sans-serif;
        transition: all 0.3s ease;
        box-sizing: border-box;
    }}
    
    .search-box input:focus {{
        outline: none;
        border-color: {ACCENT_COLOR};
        box-shadow: 0 0 0 3px rgba(52, 152, 219, 0.1);
    }}
    
    .search-icon {{
        position: absolute;
        left: 14px;
        top: 50%;
        transform: translateY(-50%);
        color: #95A5A6;
        font-size: 16px;
    }}
    
    .section {{
        margin: 16px;
        background: white;
        border-radius: 12px;
        padding: 18px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    }}
    
    .section-title {{
        font-size: 15px;
        font-weight: 600;
        color: {HEADER_COLOR};
        margin-bottom: 14px;
        display: flex;
        align-items: center;
        gap: 8px;
    }}
    
    .legend-item {{
        display: flex;
        align-items: center;
        margin-bottom: 10px;
        padding: 8px;
        border-radius: 6px;
        transition: background 0.2s ease;
    }}
    
    .legend-item:hover {{
        background: #F8F9FA;
    }}
    
    .legend-item:last-child {{
        margin-bottom: 0;
    }}
    
    .legend-symbol {{
        font-size: 20px;
        margin-right: 12px;
        min-width: 24px;
        text-align: center;
    }}
    
    .legend-text {{
        flex: 1;
    }}
    
    .legend-label {{
        font-weight: 500;
        color: {HEADER_COLOR};
        display: block;
        margin-bottom: 2px;
    }}
    
    .legend-desc {{
        font-size: 12px;
        color: #7F8C8D;
    }}
    
    .sensitivity-badge {{
        display: inline-block;
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-right: 6px;
    }}
    
    .badge-high {{
        background: #FFEBEE;
        color: #C62828;
    }}
    
    .badge-moderate {{
        background: #FFF3E0;
        color: #EF6C00;
    }}
    
    .badge-low {{
        background: #E8F5E9;
        color: #2E7D32;
    }}
    
    .condition-list {{
        max-height: 300px;
        overflow-y: auto;
        margin-top: 12px;
    }}
    
    .condition-item {{
        padding: 10px 12px;
        margin-bottom: 8px;
        background: #F8F9FA;
        border-radius: 8px;
        border-left: 3px solid #E74C3C;
        font-size: 13px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        transition: all 0.2s ease;
    }}
    
    .condition-item:hover {{
        background: #ECF0F1;
        transform: translateX(2px);
    }}
    
    .condition-name {{
        color: {HEADER_COLOR};
        font-weight: 500;
    }}
    
    .condition-score {{
        background: #E74C3C;
        color: white;
        padding: 3px 8px;
        border-radius: 12px;
        font-size: 11px;
        font-weight: 600;
    }}
    
    .category-legend {{
        display: grid;
        grid-template-columns: 1fr;
        gap: 8px;
        margin-top: 12px;
    }}
    
    .category-item {{
        display: flex;
        align-items: center;
        padding: 8px;
        border-radius: 6px;
        background: #F8F9FA;
    }}
    
    .category-color {{
        width: 16px;
        height: 16px;
        border-radius: 4px;
        margin-right: 10px;
    }}
    
    .category-name {{
        font-size: 13px;
        color: {HEADER_COLOR};
        font-weight: 500;
    }}
    
    .reference {{
        margin: 16px;
        padding: 16px;
        background: #ECEFF1;
        border-radius: 12px;
        font-size: 12px;
        color: #546E7A;
        line-height: 1.6;
    }}
    
    .reference-title {{
        font-weight: 600;
        color: {HEADER_COLOR};
        margin-bottom: 8px;
        font-size: 13px;
    }}
    
    .reference a {{
        color: {ACCENT_COLOR};
        text-decoration: none;
        font-weight: 500;
    }}
    
    .reference a:hover {{
        text-decoration: underline;
    }}
    
    .disclaimer {{
        margin: 16px;
        padding: 14px;
        background: #FFF9C4;
        border-left: 4px solid #FBC02D;
        border-radius: 8px;
        font-size: 12px;
        color: #827717;
        line-height: 1.5;
    }}
    
    .stats-grid {{
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 10px;
        margin-top: 12px;
    }}
    
    .stat-box {{
        text-align: center;
        padding: 12px 8px;
        background: #F8F9FA;
        border-radius: 8px;
    }}
    
    .stat-number {{
        font-size: 24px;
        font-weight: 700;
        color: {HEADER_COLOR};
        display: block;
    }}
    
    .stat-label {{
        font-size: 11px;
        color: #7F8C8D;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-top: 4px;
        display: block;
    }}
    
    .tab-container {{
        display: flex;
        gap: 8px;
        margin-bottom: 12px;
    }}
    
    .tab {{
        flex: 1;
        padding: 8px 12px;
        background: #F8F9FA;
        border: none;
        border-radius: 8px;
        font-size: 12px;
        font-weight: 500;
        color: #7F8C8D;
        cursor: pointer;
        transition: all 0.2s ease;
    }}
    
    .tab.active {{
        background: {ACCENT_COLOR};
        color: white;
    }}
    
    .tab-content {{
        display: none;
    }}
    
    .tab-content.active {{
        display: block;
    }}
</style>

<div class="dashboard">
    <div class="header">
        <div class="lab-name">{LAB_NAME}</div>
        <div class="test-name">{TEST_NAME}</div>
    </div>
    
    <div class="patient-info">
        <div class="row">
            <span class="label">Patient Name</span>
            <span class="value">{PATIENT_NAME}</span>
        </div>
        <div class="row">
            <span class="label">Sample ID</span>
            <span class="value">{SAMPLE_ID}</span>
        </div>
    </div>
    
    <div class="search-box">
        <span class="search-icon">🔍</span>
        <input id="nodeSearch" type="text" placeholder="Search genes, pathways, conditions...">
    </div>
    
    <div class="section">
        <div class="section-title">📊 Overview Statistics</div>
        <div class="stats-grid">
            <div class="stat-box">
                <span class="stat-number">{len(high_sensitivity)}</span>
                <span class="stat-label">High Risk</span>
            </div>
            <div class="stat-box">
                <span class="stat-number">{len(moderate_sensitivity)}</span>
                <span class="stat-label">Moderate</span>
            </div>
            <div class="stat-box">
                <span class="stat-number">{len(low_sensitivity)}</span>
                <span class="stat-label">Low Risk</span>
            </div>
        </div>
    </div>
    
    <div class="section">
        <div class="section-title">🧬 Network Legend</div>
        <div class="legend-item">
            <span class="legend-symbol" style="color:{COLORS['gene']};">●</span>
            <div class="legend-text">
                <span class="legend-label">Gene</span>
                <span class="legend-desc">Genetic influence marker</span>
            </div>
        </div>
        <div class="legend-item">
            <span class="legend-symbol" style="color:{COLORS['pathway']};">■</span>
            <div class="legend-text">
                <span class="legend-label">Pathway</span>
                <span class="legend-desc">Biological system</span>
            </div>
        </div>
        <div class="legend-item">
            <span class="legend-symbol" style="color:{COLORS['risk']};">◆</span>
            <div class="legend-text">
                <span class="legend-label">Condition</span>
                <span class="legend-desc">Wellness-related trait</span>
            </div>
        </div>
    </div>
    
    <div class="section">
        <div class="section-title">⚠️ High Genetic Sensitivity</div>
        {'<div class="condition-list">' + ''.join(f'<div class="condition-item"><span class="condition-name">{c}</span><span class="condition-score">{s}</span></div>' for c, s in high_sensitivity) + '</div>' if high_sensitivity else '<p style="color:#7F8C8D;font-size:13px;text-align:center;padding:12px;">No high sensitivity conditions detected</p>'}
    </div>
    
    <div class="section">
        <div class="section-title">⚡ Moderate Genetic Sensitivity</div>
        {'<div class="condition-list" style="max-height:200px;">' + ''.join(f'<div class="condition-item" style="border-left-color:#F39C12;"><span class="condition-name">{c}</span><span class="condition-score" style="background:#F39C12;">{s}</span></div>' for c, s in moderate_sensitivity) + '</div>' if moderate_sensitivity else '<p style="color:#7F8C8D;font-size:13px;text-align:center;padding:12px;">No moderate sensitivity conditions detected</p>'}
    </div>
    
    <div class="reference">
        <div class="reference-title">📚 Scientific Reference</div>
        Lee, C.H., Khan, A., Wang, C. <i>et al.</i><br>
        Liability threshold model-based disease risk prediction based on electronic health record phenotypes.<br>
        <i>Nature Genetics</i> 57, 2872–2881 (2025).<br>
        <a href="https://doi.org/10.1038/s41588-025-02370-4" target="_blank">View Publication →</a>
    </div>
    
    <div class="disclaimer">
        <strong>⚕️ Important Notice:</strong> This report reflects genetic tendencies and system-level sensitivity. It is not a medical diagnosis and should not replace professional medical advice.
    </div>
</div>

<script>
function searchNode() {{
  var q = document.getElementById("nodeSearch").value.toLowerCase();
  if (!q) return;
  var allNodes = nodes.get();
  for (var i = 0; i < allNodes.length; i++) {{
    var label = (allNodes[i].label || "").toLowerCase();
    if (label.includes(q)) {{
      network.focus(allNodes[i].id, {{
        scale: 1.8,
        animation: {{ 
            duration: 1000,
            easingFunction: 'easeInOutQuad'
        }}
      }});
      network.selectNodes([allNodes[i].id]);
      break;
    }}
  }}
}}

document.getElementById("nodeSearch")
  .addEventListener("keyup", function(e) {{
    if (e.key === "Enter") searchNode();
  }});

// Add smooth scrolling
document.querySelector('.dashboard').style.scrollBehavior = 'smooth';
</script>
"""

html = open(html_path, encoding="utf-8").read()
html = html.replace("<body>", "<body>" + legend_and_dashboard)
open(html_path, "w", encoding="utf-8").write(html)

print("✨ Enhanced MyWellnessMap generated successfully!")
print(f"📁 Files created in '{OUTPUT_DIR}' folder:")
print(f"   - network.html (interactive dashboard)")
print(f"   - network.png (static visualization)")
