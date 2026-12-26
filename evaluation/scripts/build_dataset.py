import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
CORPUS = ROOT / "urusov/db_creating/all_legal_documents.csv"
ARTICLE = re.compile(r"(?:^|, )Статья (\d+(?:\.\d+)*)\. (.+)$")
HEADER = re.compile(r"^([А-Яа-я]+ РФ) Статья (\d+(?:\.\d+)*)\. (.+)$", re.M)
ANNOTATION = re.compile(r"\((?:в ред\.|см\. текст|п\. [^)]*введен|часть [^)]*введена)[^)]*\)", re.I)


def read_tsv(name):
    with (HERE / name).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source, delimiter="\t"))


def read_articles():
    csv.field_size_limit(32 * 1024 * 1024)
    with CORPUS.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            metadata = row["metadata"].strip()
            match = ARTICLE.search(metadata)
            header = HEADER.search(row["content"])
            if match and header and match[1] == header[2]:
                yield *header.groups(), metadata, row["content"]


def evidence(metadata, text):
    return {"metadata": metadata, "quote": text}


def normalized(text):
    return " ".join(text.casefold().split())


def make_rule(code, article, answer, sources):
    return {"code": code, "article": article, "claim": answer, "sources": sources}


def render_source(rule):
    return f"{rule['code']}, статья {rule['article']}\n{rule['sources'][0]['quote']}"


def make_example(category, question, rules):
    return {
        "category": category,
        "user_input": question,
        "reference": "\n".join(rule["claim"] for rule in rules),
        "reference_contexts": [render_source(rule) for rule in rules],
        "evidence_groups": rules,
    }


def opening_rule(code, article, title, content):
    if re.search(r"утратил[аи]? силу|исключен[ао]?", title, re.I):
        return None
    header = f"{code} Статья {article}. {title}"
    _, found, body = content.partition(header)
    if not found:
        return None
    body = ANNOTATION.sub("", body)
    for line in body.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(("Перспективы и риски", "Ситуации, связанные", "- ")):
            continue
        if not 60 <= len(line) <= 580 or not line.endswith("."):
            return None
        if line.startswith(("(", "Ст.", "См.", "Подготовлена", "Консультант", "Примечание")):
            return None
        if re.search(r"утратил[аи]? силу|не действует|исключен[ао]?", line, re.I):
            return None
        if re.match(r"\d+(?:\.\d+)*[.)]\s", line) and not line.startswith("1. "):
            return None
        # A verbatim label must occur in the corpus even after filtering annotations.
        return line if line in content else None
    return None


def make_scenarios(by_key):
    examples = defaultdict(list)
    for row in read_tsv("scenarios.tsv"):
        code, article = row["code"], row["article"]
        if code == "ТК РФ" and (code, article) not in by_key:
            continue
        matches = []
        for _, metadata, content in by_key[(code, article)]:
            body = content[HEADER.search(content).end():]
            for line in body.splitlines():
                if normalized(row["evidence_anchor"]) in normalized(line):
                    quote = line.strip()
                    if len(quote) > 580:
                        anchor = re.search(re.escape(row["evidence_anchor"]), quote, re.I)
                        if not anchor:
                            raise ValueError(f"Cannot locate anchor in long paragraph: {code} {article}")
                        start = max(0, anchor.start() - 220)
                        end = min(len(quote), anchor.end() + 150)
                        quote = quote[start:end].strip()
                    matches.append(evidence(metadata, quote))
                    break
        if not matches:
            raise ValueError(f"No evidence for {code} {article}: {row['evidence_anchor']}")
        rule = make_rule(code, article, row["answer"], matches)
        examples[code].append(make_example("scenario", row["question"], [rule]))
    return examples


def make_candidates(by_key, scenario_keys):
    chapters = defaultdict(list)
    title_counts = Counter((code, normalized(rows[0][0])) for (code, _), rows in by_key.items())
    for (code, article), rows in by_key.items():
        if (code, article) in scenario_keys:
            continue
        title, metadata, content = rows[0]
        if title_counts[(code, normalized(title))] > 1:
            continue
        if any(other_content != content for _, _, other_content in rows):
            continue
        quote = opening_rule(code, article, title, content)
        if quote:
            sources = [evidence(label, quote) for _, label, _ in rows]
            rule = make_rule(code, article, re.sub(r"^1\.\s+", "", quote), sources)
            chapter = metadata[:ARTICLE.search(metadata).start()]
            chapters[(code, chapter)].append((title, rule))
    return chapters


def paired_example(pair):
    (first_title, first), (second_title, second) = pair
    code = first["code"]
    question = (
        f"Какие правила сформулированы в начале двух статей {code} "
        f"по темам «{first_title}» и «{second_title}»? Ответьте по каждой теме отдельно."
    )
    return make_example("two_articles", question, [first, second])


def single_example(candidate, index):
    title, rule = candidate
    code, article = rule["code"], rule["article"]
    if index % 4 == 0:
        question = f"Какое правило сформулировано в начале статьи {article} {code}?"
        return make_example("article_lookup", question, [rule])
    question = f"Найдите в {code} норму по теме «{title}». Какое правило открывает статью?"
    return make_example("topic_lookup", question, [rule])


def build():
    by_key = defaultdict(list)
    for code, article, title, metadata, content in read_articles():
        by_key[(code, article)].append((title, metadata, content))

    scenarios = make_scenarios(by_key)
    scenario_keys = {
        (rule["code"], rule["article"])
        for examples in scenarios.values()
        for example in examples
        for rule in example["evidence_groups"]
    }
    chapters = make_candidates(by_key, scenario_keys)
    rng = random.Random(42)
    pairs_by_code = defaultdict(list)
    for (code, _), candidates in chapters.items():
        pairs_by_code[code].extend(zip(candidates[::2], candidates[1::2]))

    splits = [[], []]
    paired_keys = set()
    for code in sorted(scenarios):
        for index, example in enumerate(scenarios[code]):
            splits[index % 2].append(example)
    for code, pairs in sorted(pairs_by_code.items()):
        quota = {"ГК РФ": 44, "АПК РФ": 36}.get(code, 16)
        for index, pair in enumerate(rng.sample(pairs, quota)):
            splits[index % 2].append(paired_example(pair))
            paired_keys.update((code, rule["article"]) for _, rule in pair)

    singles = defaultdict(list)
    for (code, _), candidates in chapters.items():
        singles[code].extend(
            candidate for candidate in candidates if (code, candidate[1]["article"]) not in paired_keys
        )
    for candidates in singles.values():
        rng.shuffle(candidates)
    codes = sorted(singles)
    index = 0
    while any(len(split) < 500 for split in splits):
        for code in codes:
            for split in splits:
                if len(split) < 500 and singles[code]:
                    split.append(single_example(singles[code].pop(), index))
            index += 1
        if not any(singles.values()) and any(len(split) < 500 for split in splits):
            raise ValueError("Corpus too small for two datasets")

    retrieval, generation = splits
    generation_rules = defaultdict(list)
    for example in generation:
        for rule in example["evidence_groups"]:
            generation_rules[rule["code"]].append(rule)
    for example in generation:
        rules = example["evidence_groups"]
        distractors = [rule for rule in generation_rules[rules[0]["code"]] if rule not in rules]
        contexts = example["reference_contexts"] + [render_source(rule) for rule in rng.sample(distractors, 2)]
        rng.shuffle(contexts)
        example["generation_contexts"] = contexts

    if len({normalized(row["user_input"]) for split in splits for row in split}) != 1000:
        raise ValueError("Expected 1000 unique questions")
    for name, examples in zip(("retrieval", "generation"), splits, strict=True):
        rng.shuffle(examples)
        with (HERE / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as destination:
            for index, example in enumerate(examples, start=1):
                row = {"id": f"{name}-{index:04d}", **example}
                destination.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(name, Counter(row["category"] for row in examples))
    print("Corpus SHA-256:", hashlib.sha256(CORPUS.read_bytes()).hexdigest())


if __name__ == "__main__":
    build()
