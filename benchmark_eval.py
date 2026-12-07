import glob
import json
import os
import re
import time
from dotenv import load_dotenv
import numpy as np
from openai import OpenAI
from rich.console import Console
from rich.table import Table
from sentence_transformers import SentenceTransformer

load_dotenv()
console = Console()

API_KEY = os.getenv("OPENROUTER_API_KEY")
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=API_KEY,
    default_headers={"HTTP-Referer": "http://localhost", "X-Title": "HR-Lab4-Benchmark"},
)


def detect_free_long_models():
    try:
        models = client.models.list().data
        candidates = [
            m.id for m in models
            if m.id.endswith(":free")
            and getattr(m, "context_length", 0) >= 200000
            and "nemotron" not in m.id
        ]
        if "openrouter/free" not in candidates:
            candidates.append("openrouter/free")
        console.print(f"[cyan]Доступные модели >= 200K токенов: {candidates}[/cyan]")
        return candidates
    except Exception:
        return ["openrouter/free"]


MODEL_CANDIDATES = detect_free_long_models()


def call_llm_with_fallback(messages: list[dict], max_tokens: int = 1200):
    t0 = time.perf_counter()
    for target_model in MODEL_CANDIDATES:
        try:
            resp = client.chat.completions.create(
                model=target_model,
                messages=messages,
                temperature=0.1,
                max_tokens=max_tokens,
            )
            elapsed = round(time.perf_counter() - t0, 2)
            msg = resp.choices[0].message
            text = msg.content or getattr(msg, "reasoning", None) or ""
            text = text.strip()
            if not text:
                raise ValueError("Модель вернула пустой ответ")
            usage = resp.usage
            p_tok = usage.prompt_tokens if usage else 0
            c_tok = usage.completion_tokens if usage else 0
            return text, elapsed, p_tok, c_tok, target_model
        except Exception as e:
            console.print(f"[yellow]Пропуск {target_model}: {e}. Пробуем следующую...[/yellow]")
            time.sleep(3)
    raise RuntimeError("Не удалось получить ответ ни от одной модели OpenRouter.")


def load_corpus():
    docs = []
    for path in sorted(glob.glob("docs_corpus/*.txt")):
        with open(path, "r", encoding="utf-8") as f:
            docs.append({"source": os.path.basename(path), "text": f.read()})
    return docs


def chunk_documents(docs, chunk_size=750, overlap=150):
    chunks = []
    for doc in docs:
        text = doc["text"]
        start = 0
        idx = 0
        while start < len(text):
            fragment = text[start:start + chunk_size].strip()
            if fragment:
                chunks.append({"source": doc["source"], "chunk_id": idx, "text": fragment})
                idx += 1
            start += chunk_size - overlap
    return chunks


class LocalVectorIndex:
    def __init__(self, model_name="paraphrase-multilingual-MiniLM-L12-v2"):
        console.print(f"[cyan]Загрузка модели эмбеддингов {model_name}...[/cyan]")
        self.encoder = SentenceTransformer(model_name)
        self.chunks = []
        self.embeddings = None

    def build(self, chunks):
        t0 = time.perf_counter()
        self.chunks = chunks
        vecs = self.encoder.encode([c["text"] for c in chunks], normalize_embeddings=True, show_progress_bar=False)
        self.embeddings = np.array(vecs, dtype=np.float32)
        console.print(f"[green]Векторный индекс RAG построен: {len(chunks)} чанков за {round(time.perf_counter() - t0, 2)} сек.[/green]")

    def search(self, query: str, top_k: int = 5):
        q_vec = self.encoder.encode([query], normalize_embeddings=True)[0]
        scores = np.dot(self.embeddings, q_vec)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [
            {"source": self.chunks[i]["source"], "score": round(float(scores[i]), 4), "text": self.chunks[i]["text"]}
            for i in top_indices
        ]


def answer_via_rag(query: str, index: LocalVectorIndex):
    t0 = time.perf_counter()
    retrieved = index.search(query, top_k=5)
    search_time = round(time.perf_counter() - t0, 3)

    context_block = "\n\n---\n\n".join(
        [f"[Источник: {r['source']}, score={r['score']}]\n{r['text']}" for r in retrieved]
    )
    messages = [
        {
            "role": "system",
            "content": (
                "Ты — корпоративный HR-ассистент. Отвечай строго по приведённым фрагментам регламентов. "
                "Указывай точные цифры и условия. Если ответа в фрагментах нет — прямо напиши, что информация отсутствует."
            ),
        },
        {"role": "user", "content": f"Контекст:\n{context_block}\n\nВопрос: {query}"},
    ]
    ans, llm_time, p_tok, c_tok, used_model = call_llm_with_fallback(messages)
    return {
        "answer": ans,
        "latency_sec": round(search_time + llm_time, 2),
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "model": used_model,
    }


def answer_via_long_context(query: str, full_corpus_text: str):
    messages = [
        {
            "role": "system",
            "content": (
                "Ты — корпоративный HR-ассистент. Тебе передан полный массив нормативных документов компании. "
                "Найди нужные разделы и дай точный ответ с цифрами. Если информации нет в документах — прямо сообщи об этом."
            ),
        },
        {"role": "user", "content": f"Документы компании:\n\n{full_corpus_text}\n\n====================\nВопрос: {query}"},
    ]
    ans, llm_time, p_tok, c_tok, used_model = call_llm_with_fallback(messages)
    return {
        "answer": ans,
        "latency_sec": llm_time,
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "model": used_model,
    }


KEY_FACTS = {
    "Q1": ["42 000", "42000", "3 года", "senior"],
    "Q2": ["нет", "не предусмотрена", "senior"],
    "Q3": ["не может", "не включаются", "110 000", "110000"],
    "Q4": ["75 000", "75000", "12 месяцев"],
    "Q5": ["3 200", "3200", "двойном", "2 часа"],
    "Q6": ["21:30", "1 800", "1800", "18 000", "18000"],
    "Q7": ["lib-2026-tech"],
    "Q8": ["отсутствует", "нет информации", "не предусмотрен", "не предоставляет"],
}


def score_by_facts(qid: str, answer: str) -> int:
    low = answer.lower()
    facts = KEY_FACTS.get(qid, [])
    if not facts:
        return 5
    if qid in ("Q1", "Q3", "Q4", "Q5", "Q6"):
        norm = re.sub(r"(?<=\d)\s+(?=\d)", "", low)
        unique_groups = set()
        for f in facts:
            f_clean = re.sub(r"(?<=\d)\s+(?=\d)", "", f.lower())
            if f_clean in norm:
                unique_groups.add(f_clean)
        ratio = len(unique_groups) / max(1, len(set(re.sub(r"(?<=\d)\s+(?=\d)", "", x.lower()) for x in facts)))
        return min(5, max(1, round(ratio * 5)))
    hits = sum(1 for f in facts if f.lower() in low)
    return 5 if hits >= 1 else 1


def main():
    docs = load_corpus()
    full_corpus_text = "\n\n====================================\n\n".join([d["text"] for d in docs])
    chunks = chunk_documents(docs)

    index = LocalVectorIndex()
    index.build(chunks)

    with open("test_queries.json", "r", encoding="utf-8") as f:
        queries = json.load(f)

    results = []
    for item in queries:
        qid = item["id"]
        qtext = item["query"]
        console.print(f"\n[bold blue]Обработка {qid} ({item['category']})...[/bold blue]")

        rag_res = answer_via_rag(qtext, index)
        rag_res["quality_score"] = score_by_facts(qid, rag_res["answer"])
        console.print(f"[green]RAG ({rag_res['model']}): {rag_res['quality_score']}/5 | {rag_res['prompt_tokens']} tok | {rag_res['latency_sec']}s[/green]")
        time.sleep(4)

        lc_res = answer_via_long_context(qtext, full_corpus_text)
        lc_res["quality_score"] = score_by_facts(qid, lc_res["answer"])
        console.print(f"[magenta]Long-Ctx ({lc_res['model']}): {lc_res['quality_score']}/5 | {lc_res['prompt_tokens']} tok | {lc_res['latency_sec']}s[/magenta]")
        time.sleep(4)

        results.append({
            "id": qid,
            "category": item["category"],
            "query": qtext,
            "ground_truth": item["ground_truth"],
            "rag": rag_res,
            "long_context": lc_res,
        })

    with open("benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    table = Table(title="Сравнение методов извлечения знаний: RAG vs LLM с длинным контекстом")
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Категория запроса", style="white")
    table.add_column("RAG Балл (0-5)", justify="center", style="green")
    table.add_column("RAG Токены / Время", justify="right", style="green")
    table.add_column("Long-Ctx Балл (0-5)", justify="center", style="magenta")
    table.add_column("Long-Ctx Токены / Время", justify="right", style="magenta")

    for r in results:
        table.add_row(
            r["id"],
            r["category"],
            str(r["rag"]["quality_score"]),
            f"{r['rag']['prompt_tokens']} tok / {r['rag']['latency_sec']}s",
            str(r["long_context"]["quality_score"]),
            f"{r['long_context']['prompt_tokens']} tok / {r['long_context']['latency_sec']}s",
        )

    console.print("\n")
    console.print(table)

    avg_rag_score = round(sum(r["rag"]["quality_score"] for r in results) / len(results), 2)
    avg_lc_score = round(sum(r["long_context"]["quality_score"] for r in results) / len(results), 2)
    avg_rag_tok = int(sum(r["rag"]["prompt_tokens"] for r in results) / len(results))
    avg_lc_tok = int(sum(r["long_context"]["prompt_tokens"] for r in results) / len(results))
    avg_rag_time = round(sum(r["rag"]["latency_sec"] for r in results) / len(results), 2)
    avg_lc_time = round(sum(r["long_context"]["latency_sec"] for r in results) / len(results), 2)

    console.print("\n[bold]ИТОГОВЫЕ СРЕДНИЕ ПОКАЗАТЕЛИ:[/bold]")
    console.print(f"• [green]RAG:[/green] Средняя оценка = {avg_rag_score}/5.0 | Входных токенов = {avg_rag_tok} | Задержка = {avg_rag_time} сек")
    console.print(f"• [magenta]Long-Context LLM:[/magenta] Средняя оценка = {avg_lc_score}/5.0 | Входных токенов = {avg_lc_tok} | Задержка = {avg_lc_time} сек")


if __name__ == "__main__":
    main()
