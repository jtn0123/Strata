"""Complete synthetic receipts and failure cases for the parked comparison tools; no native execution."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import benchmark_q2
import benchmark_tuning

ANSWER_NAMES = ('multiply', 'different-multiply', 'sum', 'extract-json', 'sort-unique-json',
                'updated-label', 'ledger', 'python-function')


def digest(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


def completed_checks(repeats=1, cached=False):
    response = {'choices': [{'finish_reason': 'stop', 'message': {'content': 'fixture'}}]}
    checks = [{'prompt': text, 'expected': answer, 'passed': True, 'response': copy.deepcopy(response)}
              for text, answer in (
                  ('What is 17 multiplied by 23? Reply with only the number.', '391'),
                  ("The lab's secret label is violet-730. Repeat only that exact label.", 'violet-730'))]
    checks += [{'name': name, 'temperature': temp, 'passed': True, 'response': copy.deepcopy(response)}
               for temp in (0, 0.6) for name in ANSWER_NAMES]
    if cached:
        checks += [{'name': 'cached-ledger', 'budget': n, 'repeat': r, 'passed': True}
                   for n in (512, 2048) for r in range(repeats + 1)]
    return checks


def run_evidence(engine, rate, repeats=1, cached=False):
    model = {'files': [{'path': 'fixture.gguf', 'size_bytes': 7, 'sha256': digest('weights')}]}
    sources = {name: {'revision': 'a' * 40, 'dirty': ''} for name in ('llama_cpp', 'strata_macos')}
    record = dict(status='passed', model=model, runtime={name: {'revision': pin['revision']}
                                                       for name, pin in sources.items()}, actual_sources=sources,
                  model_provenance={'models': {'flash': dict(registry=model, files=[dict(
                      path='models/flash/fixture.gguf', sha256=digest('weights'), identity=dict(size=7))])}},
                  workload_sha256=digest('workload'),
                  selected_engine=dict(engine=engine, directory='vendor/fixture', revision='a' * 40,
                                       source_diff_sha256=digest(engine), artifacts={'llama-server': digest(engine)}),
                  memory=dict(guard=None, monitor_healthy=True, monitor_error=None, child_exited=True,
                              baseline_before_launch=True, live_samples=2, samples=3, swap_growth_bytes=0,
                              normal_pressure_required=True, normal_pressure_observed=True, pressure_live_samples=2),
                  checks=completed_checks(repeats, cached), cases=[], cached_cases=[])
    if cached:
        record['draft_model'] = copy.deepcopy(model)
        record['model_provenance']['models']['mtp_shared_packed_q3'] = copy.deepcopy(
            record['model_provenance']['models']['flash'])
    return record


def fresh_case(name, n, repeat, rate, predict):
    ids = [1] * predict
    timings = dict(predicted_n=predict, prompt_n=n, cache_n=0, predicted_ms=predict / rate * 1000,
                   prompt_ms=n / 600 * 1000, predicted_per_second=rate, prompt_per_second=600)
    return dict(workload=name, prompt_tokens=n, repeat=repeat, prompt_sha256=digest(f'{name}-{n}'),
                output_tokens=predict, generation_tok_s=rate, prompt_tok_s=600, ttft_s=1,
                wall_s=1 + predict / rate,
                response={'generated_token_ids': ids, 'final': {'timings': timings}})


def q2_records(repeats=1):
    records = []
    for i, engine in enumerate(benchmark_q2.ORDER):
        args = benchmark_q2.settings(engine, str(i), repeats=repeats)
        record = run_evidence(engine, 50, repeats)
        record['settings'] = vars(args)
        rate = 50 if engine == 'q2-masked' else 40
        record['cases'] = [fresh_case('synthetic', n, r, rate, args.predict)
                           for n in (512, 2048) for r in range(1, repeats + 1)]
        records.append(record)
    return records


def tuning_records(repeats=1):
    order = (2, 1, 1, 2)
    records = []
    for i, value in enumerate(order):
        args = benchmark_tuning.settings('depth', value, str(i), repeats=repeats)
        rate = 50 if value == 1 else 40
        record = run_evidence('mtp-shared', rate, repeats, True)
        record['settings'] = vars(args)
        record['cases'] = [fresh_case(name, n, r, rate, args.predict)
                           for name, n in (('synthetic', 512), ('synthetic', 2048), ('code', 64), ('prose', 80))
                           for r in range(1, repeats + 1)]
        for n in (512, 2048):
            for r in range(repeats + 1):
                ids = [1, 2, 99]
                prompt_ids = [4] * n
                record['cached_cases'].append(dict(
                    history_budget=n, repeat=r, warmup=r == 0, prompt_tokens=n, prompt_token_ids=prompt_ids,
                    prompt_sha256=hashlib.sha256(json.dumps(prompt_ids).encode()).hexdigest(), token_ids=ids,
                    max_new=96, status='accepted', expected=['fixture'], text='fixture',
                    ttft_s=.25, wall_s=.25 + 3 / rate,
                    native_timings=dict(predicted_n=3, prompt_n=4, cache_n=n - 4, predicted_ms=3000 / rate,
                                        prompt_ms=10, predicted_per_second=rate, prompt_per_second=600)))
        records.append(record)
    return records, order


class LegacyAcceptanceTests(unittest.TestCase):
    def comparisons(self):
        yield 'q2', q2_records(), benchmark_q2.compare
        records, order = tuning_records()
        yield 'tuning', records, lambda rows: benchmark_tuning.compare(rows, order, 'depth', repeats=1)

    def test_complete_healthy_receipts_still_score(self):
        for name, records, compare in self.comparisons():
            with self.subTest(tool=name):
                self.assertTrue(compare(records))

    def test_launch_evidence_is_required_and_strict(self):
        mutations = [
            lambda r: r.pop('selected_engine'),
            lambda r: r.update(selected_engine={}),
            lambda r: r['selected_engine'].update(artifacts={}),
            lambda r: r.pop('model'), lambda r: r.pop('runtime'),
            lambda r: r.pop('model_provenance'), lambda r: r.pop('actual_sources'),
            lambda r: r.update(model={'fake': True}),
            lambda r: r['model_provenance'].update(models={}),
            lambda r: r['model_provenance']['models']['flash'].update(files=[]),
            lambda r: r['model_provenance']['models']['flash']['files'][0].update(sha256='0' * 64),
            lambda r: r['model_provenance']['models']['flash']['files'][0]['identity'].update(size=1),
            lambda r: r['selected_engine'].update(engine='other'),
            lambda r: r['selected_engine']['artifacts'].pop('llama-server'),
            lambda r: r['actual_sources']['llama_cpp'].update(dirty=' M fixture.cpp'),
            lambda r: r.pop('workload_sha256'),
            lambda r: r['memory'].update(swap_growth_bytes=1),
            lambda r: r['memory'].update(swap_growth_bytes=False),
            lambda r: r['memory'].pop('swap_growth_bytes'),
            lambda r: r['memory'].update(monitor_healthy=False),
            lambda r: r['memory'].update(child_exited=False),
            lambda r: r['memory'].update(live_samples=0),
            lambda r: r['memory'].update(baseline_before_launch=False),
            lambda r: r['memory'].update(normal_pressure_observed=False),
            lambda r: r.update(checks=[]),
            lambda r: r['checks'].pop(),
            lambda r: r['checks'][0].update(passed=1),
            lambda r: r['checks'][2].update(temperature=True),
            lambda r: r['checks'][0]['response']['choices'][0].update(finish_reason='length'),
            lambda r: r['cases'][0]['response']['final']['timings'].update(predicted_per_second=99),
            lambda r: r['cases'][0].update(output_tokens=1),
        ]
        for name, original, compare in self.comparisons():
            for i, mutation in enumerate(mutations):
                with self.subTest(tool=name, mutation=i):
                    records = copy.deepcopy(original)
                    mutation(records[1])
                    with self.assertRaises(ValueError):
                        compare(records)

    def test_same_engine_identity_cannot_change_between_launches(self):
        for name, records, compare in self.comparisons():
            with self.subTest(tool=name):
                records[2]['selected_engine']['artifacts']['llama-server'] = digest('changed')
                with self.assertRaises(ValueError):
                    compare(records)

    def test_bad_metrics_including_discarded_cases_are_rejected(self):
        for name, original, compare in self.comparisons():
            for bad in (float('nan'), float('inf'), 0, -1, True):
                with self.subTest(tool=name, bad=bad):
                    records = copy.deepcopy(original)
                    records[1]['cases'][0]['generation_tok_s'] = bad
                    with self.assertRaises(ValueError):
                        compare(records)

    def test_full_workload_inventory_is_not_inferred_from_first_receipt(self):
        records, order = tuning_records()
        for record in records:
            record['cases'] = [c for c in record['cases'] if c['prompt_tokens'] != 2048]
        with self.assertRaises(ValueError):
            benchmark_tuning.compare(records, order, 'depth', repeats=1)

    def test_extra_cases_and_duplicate_repetitions_are_rejected(self):
        for name, original, compare in self.comparisons():
            with self.subTest(tool=name, fault='extra'):
                records = copy.deepcopy(original)
                records[1]['cases'].append(fresh_case('unexpected', 128, 1, 500, 512))
                with self.assertRaises(ValueError):
                    compare(records)
        records, order = tuning_records(2)
        for record in records:
            record['cases'][1] = copy.deepcopy(record['cases'][0])
        with self.assertRaises(ValueError):
            benchmark_tuning.compare(records, order, 'depth', repeats=2)

    def test_cached_warmups_checks_and_counters_must_match(self):
        for change in (
            lambda r: r['cached_cases'][0].update(warmup=False),
            lambda r: r['cached_cases'][1]['native_timings'].update(predicted_n=100),
            lambda r: r['cached_cases'][1].update(status='rejected'),
            lambda r: r['checks'].pop(),
        ):
            records, order = tuning_records()
            change(records[1])
            with self.assertRaises(ValueError):
                benchmark_tuning.compare(records, order, 'depth', repeats=1)

    def test_all_arms_changing_the_workload_source_still_need_valid_numerical_evidence(self):
        records = q2_records()
        for record in records:
            record['settings']['prompts'] = [512]
        with self.assertRaises(ValueError):
            benchmark_q2.compare(records)
        records = q2_records()
        records[1]['workload_sha256'] = digest('other workload')
        with self.assertRaises(ValueError):
            benchmark_q2.compare(records)


if __name__ == '__main__':
    unittest.main()
