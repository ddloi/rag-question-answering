"""Read-only preflight for the demo page. Run from RAG: python -m scripts.check_demo [--neural].

Checks that the page and its API answer, the sample questions are valid, and the dataset and
checkpoints of the three models (plus the optional improved Model 3) are present. With --neural it
loads every model and runs one sample question, comparing the answers with the saved dev run.
"""
import argparse
import json
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--neural', action='store_true', help='Load the models and run one sample question; no downloads')
    args = parser.parse_args()
    try:
        from fastapi.testclient import TestClient
        from ragqa import research_web
        from ragqa.web import app

        with TestClient(app) as client:
            for path in ('/', '/static/app.js', '/static/style.css', '/api/info'):
                if client.get(path).status_code != 200:
                    raise RuntimeError(f'Endpoint failed: {path}')
            if client.post('/api/execute', json={'query': '   '}).status_code != 422:
                raise RuntimeError('Blank query validation check failed')
            info = client.get('/api/info').json()
        cases = info['cases']
        if not cases or any(not {'id', 'label', 'question', 'saved'} <= set(c) for c in cases):
            raise ValueError('ragqa/demo_cases.json is missing or malformed; run python -m scripts.select_demo_cases')
        print(f"PASS page and API: {len(cases)} sample questions; corpus {info['counts'].get('chunks', '?')} chunks")
        print(f"Three models available: {info['available']} · improved Model 3 available: {info['improved_available']}")
        if not info['available']:
            raise RuntimeError('Dataset or the two T5 checkpoints of research_v1 are missing')
        if args.neural:
            runtime = research_web.DemoRuntime()
            if info['improved_available'] and runtime.improved is None:
                raise RuntimeError('Improved Model 3 is marked available but failed to load')
            sample = next((c for c in cases if c['saved'].get('improved')), cases[0]) if runtime.improved else cases[0]
            result = runtime.answer(sample['question'])
            answers = {k: v['answer'] for k, v in result['systems'].items()}
            saved = {k: v['answer'] for k, v in sample['saved'].items() if k in answers}
            print(json.dumps({'question': sample['question'], 'device': runtime.rag.device, 'answers': answers},
                             ensure_ascii=False))
            if answers != saved:
                raise RuntimeError(f'Answers differ from the saved dev run: {saved}')
            print('PASS neural run matches the saved dev answers')
        return 0
    except Exception as exc:
        print(f'FAIL: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
