"""Step 4. Open the search page in your browser."""
import gradio as gr

from financial_search.engine import SearchEngine
from financial_search.signals import summarize

METHOD_LABELS = {
    "Keywords + meaning": "hybrid",
    "Keywords only": "keyword",
    "Keywords + meaning + synonyms": "synonyms",
    "Keywords + meaning + feedback": "feedback",
}
COLUMNS = ["headline", "stocks", "date", "sentiment", "trend", "score"]

engine = SearchEngine.load("data/index.pkl")


def run(query, method, trend, sentiment, alpha, top_k):
    results = engine.search(
        query or "",
        method=METHOD_LABELS[method],
        top_k=int(top_k),
        alpha=alpha,
        trend=None if trend == "all" else trend,
        sentiment=None if sentiment == "all" else sentiment,
    )
    table = results.assign(
        date=results["date"].dt.strftime("%Y-%m-%d"),
        stocks=results["stocks"].map(lambda s: " ".join(s.split()[:4]) + (" ..." if len(s.split()) > 4 else "")),
    )[COLUMNS]
    return summarize(results), table


with gr.Blocks(title="Financial News Search") as demo:
    gr.Markdown(f"# Financial News Search\nSearch {len(engine.news):,} headlines by keywords and by meaning.")
    with gr.Row():
        query = gr.Textbox(label="Search", placeholder="e.g. chip makers facing weak demand", scale=4)
        button = gr.Button("Search", variant="primary", scale=1)
    with gr.Row():
        method = gr.Dropdown(list(METHOD_LABELS), value="Keywords + meaning", label="Method")
        trend = gr.Dropdown(["all", "increase", "decrease", "neutral"], value="all", label="Price direction")
        sentiment = gr.Dropdown(["all", "positive", "negative", "neutral"], value="all", label="Sentiment")
        alpha = gr.Slider(0, 1, value=0.5, step=0.05, label="Keyword weight")
        top_k = gr.Slider(5, 20, value=10, step=1, label="Results")
    mood = gr.Textbox(label="Overall mood", interactive=False)
    table = gr.Dataframe(headers=COLUMNS, wrap=True, label="Results",
                         column_widths=["46%", "14%", "12%", "10%", "10%", "8%"])
    gr.Examples([["chip makers facing weak demand"], ["airlines raise ticket prices"], ["company sued over drug side effects"]], query)

    inputs = [query, method, trend, sentiment, alpha, top_k]
    button.click(run, inputs, [mood, table])
    query.submit(run, inputs, [mood, table])

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
