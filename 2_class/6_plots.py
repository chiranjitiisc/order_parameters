import os, sys
# ---- op_pipeline: run from anywhere; all outputs go to 2_classification/output ----
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from oppipe.settings import Settings
SETTINGS = Settings()
OUT = os.path.join(HERE, "output")
os.makedirs(OUT, exist_ok=True)
os.chdir(OUT)
# -----------------------------------------------------------------------------------
import pandas as pd
df = pd.read_csv('combined_labelled_umap.csv')  # <- change to your data file
import matplotlib.pyplot as plt

x_col, y_col = 'LQ_3avg', 'Q_6avg'
label_col = 'cluster_label'   # or 'predicted_class', 'cluster_label', etc.

label_map = {c: c for c in sorted(df['cluster_label'].unique())}  # FIX: any number of clusters; rename here if you like
df['phase_name'] = df[label_col].map(label_map)
label_col = 'phase_name'   # plot using the renamed column

plt.figure(figsize=(7, 6))
for cls in df[label_col].unique():
    mask = df[label_col] == cls
    plt.scatter(df.loc[mask, x_col], df.loc[mask, y_col], s=5, alpha=0.5, label=cls)

plt.xlabel(x_col)
plt.ylabel(y_col)
plt.title(f'{y_col} vs {x_col} by {label_col}')
plt.legend(markerscale=3)
plt.tight_layout()
os.makedirs('artifacts', exist_ok=True)
plt.savefig(os.path.join('artifacts', 'plots_2d.png'), dpi=200)
print('saved -> artifacts/plots_2d.png')
if os.environ.get('SHOW_PLOTS', '1') == '1':
    plt.show()
plt.close()
import plotly.graph_objects as go

x_col, y_col, z_col = 'Q_6avg', 'Q_2avg', 'LQ_3avg'
label_col = 'cluster_label'

label_map = {c: c for c in sorted(df['cluster_label'].unique())}
df['phase_name'] = df[label_col].map(label_map)
label_col = 'phase_name'   # plot using the renamed column

fig = go.Figure()
for cls in df[label_col].unique():
    mask = df[label_col] == cls
    fig.add_trace(go.Scatter3d(
        x=df.loc[mask, x_col], y=df.loc[mask, y_col], z=df.loc[mask, z_col],
        mode='markers', name=str(cls),
        marker=dict(size=1, opacity=0.5)
    ))

fig.update_layout(
    title=f'{x_col} vs {y_col} vs {z_col} by {label_col}',
    scene=dict(xaxis_title=x_col, yaxis_title=y_col, zaxis_title=z_col),
    width=800, height=650
)
fig.write_html(os.path.join('artifacts', 'plots_3d.html'))
print('saved -> artifacts/plots_3d.html')
if os.environ.get('SHOW_PLOTS', '1') == '1':
    fig.show()