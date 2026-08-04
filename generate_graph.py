# generate_graph.py
from agent import app

try:
    png_data = app.get_graph().draw_mermaid_png()
    with open("graph.png", "wb") as f:
        f.write(png_data)
    print("Graph saved successfully as graph.png!")
except Exception as e:
    print(f"Could not generate PNG automatically: {e}")
    print("\nMermaid diagram code (paste into mermaid.live if needed):")
    print(app.get_graph().draw_mermaid())