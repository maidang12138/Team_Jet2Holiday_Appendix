"""Compare past-only community price signals on the unified group splits."""
import sys as _submission_sys
from pathlib import Path as _SubmissionPath
for _submission_parent in _SubmissionPath(__file__).resolve().parents:
    if (_submission_parent / 'project_config.py').is_file():
        _submission_sys.path.insert(0, str(_submission_parent))
        break
from project_config import activate as _submission_activate
_submission_activate()

import argparse
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
DEFAULT_COMPARISON = __import__('project_config').GROUP_OUTPUT
DEFAULT_OUTPUT = __import__('project_config').GROUP_OUTPUT/'historical_prices'
FAMILIES = {
    'district_reference': ('district_log_unit', 'history_log_count'),
    'raw_price_tier': ('district_log_unit', 'history_log_count', 'raw_tier'),
    'adjusted_premium': ('district_log_unit', 'history_log_count', 'premium'),
    'adjusted_tier': ('district_log_unit', 'history_log_count', 'premium_tier'),
}
HALF_LIFE_MONTHS = 12
WINDOW_MONTHS = 36
MIN_HISTORY = 3
PRIOR_WEIGHT = 10
MIN_TIER_GROUPS = 10


def setup(source):
    global comparison, np, pd
    sys.path.insert(0, str(source))
    import compare as comparison
    import numpy as np
    import pandas as pd

    warnings.filterwarnings('ignore', message='X does not have valid feature names.*')
    warnings.filterwarnings('ignore', message='Found unknown categories.*')


def keys(frame):
    frame = frame[['community_id', 'district', 'use']].copy()
    frame['district'] = frame.district.fillna('未知')
    frame['use'] = frame['use'].fillna('未知')
    return frame


def historical_residuals(train):
    # Annual rolling, attribute-adjusted predictions with only earlier years in each fit.
    pipeline_module = comparison.exp
    parts = []
    for year in sorted(train.dealDate.str[:4].unique()):
        start = pd.Timestamp(f'{year}-01-01')
        past = train.loc[train.dealDate.lt(start.date().isoformat()) &
                         train.dealDate.ge((start - pd.DateOffset(years=3)).date().isoformat())]
        period = train.loc[train.dealDate.str.startswith(year)]
        if len(past) < 2000:
            continue
        # Keep the district category; exclude coordinates so the reference does not memorize communities.
        reference = pipeline_module.make_pipeline('Ridge', {'alpha': 10}, level='geography')
        number, _ = pipeline_module.feature_columns('geography')
        number = [name for name in number if name not in ('latitude', 'longitude')]
        pre = reference['preprocess']
        pre.transformers[0] = ('num', pre.transformers[0][1], number)
        log_unit = np.log(past.price_wan.to_numpy() / past.area.to_numpy())
        reference.fit(past, log_unit)
        verified = keys(period)
        verified['month'] = pd.PeriodIndex(period.dealDate, freq='M').asi8
        verified['unit'] = period.price_wan / period.area
        verified['log_unit'] = np.log(verified.unit)
        verified['raw_residual'] = verified.log_unit - reference.predict(period)
        assert past.dealDate.max() < period.dealDate.min()
        parts.append(verified)
    history = pd.concat(parts)
    local = history.groupby(['month', 'district', 'use']).raw_residual
    city = history.groupby(['month', 'use']).raw_residual.transform('median')
    support = local.transform('size')
    center = (support * local.transform('median') + 20 * city) / (support + 20)
    # Source-month aggregates enter the forecast only after that month ends.
    history['residual'] = (history.raw_residual - center).clip(-.7, .7)
    return history


def assign_tiers(stats, source, destination):
    stats[destination] = np.nan
    for _, group in stats.groupby('use'):
        eligible = group.loc[group.n.ge(MIN_HISTORY), source]
        if len(eligible) >= MIN_TIER_GROUPS:
            low, high = eligible.quantile([.3, .7])
            if low < high:
                stats.loc[eligible.index, destination] = np.searchsorted([low, high], eligible, side='left')


def snapshot(history, as_of):
    eligible = history.loc[history.month.lt(as_of) & history.month.ge(as_of - WINDOW_MONTHS)].copy()
    eligible['weight'] = np.exp2(-(as_of - eligible.month - 1) / HALF_LIFE_MONTHS)
    eligible['price_sum'] = eligible.unit * eligible.weight
    eligible['log_sum'] = eligible.log_unit * eligible.weight
    eligible['residual_sum'] = eligible.residual * eligible.weight
    market = eligible.groupby(['district', 'use']).agg(log_sum=('log_sum', 'sum'), weight=('weight', 'sum'))
    market['district_log_unit'] = market.log_sum / market.weight
    group = ['community_id', 'use']
    communities = eligible.groupby(group).agg(n=('weight', 'size'), weight=('weight', 'sum'),
                                               price_sum=('price_sum', 'sum'), error=('residual_sum', 'sum'))
    communities = communities.reset_index()
    communities['raw_mean'] = communities.price_sum / communities.weight
    communities['premium'] = communities.error / (communities.weight + PRIOR_WEIGHT)
    communities['history_log_count'] = np.log1p(communities.n)
    assign_tiers(communities, 'raw_mean', 'raw_tier')
    assign_tiers(communities, 'premium', 'premium_tier')
    return communities[['community_id', 'use', 'n', 'history_log_count', 'raw_tier',
                        'premium', 'premium_tier']], market[['district_log_unit']].reset_index()


def attach_history(train, target):
    history = historical_residuals(train)
    train_months = pd.PeriodIndex(train.dealDate, freq='M').asi8
    cutoff = pd.Period(target.dealDate.min(), freq='M').ordinal
    assert train_months.max() < cutoff
    query = pd.concat([keys(train).assign(as_of=train_months), keys(target).assign(as_of=cutoff)])
    attached = []
    for as_of, rows in query.groupby('as_of', sort=True):
        community, district = snapshot(history, as_of)
        matched = (rows.reset_index(names='row_index')
                   .merge(community, how='left', on=['community_id', 'use'], validate='many_to_one')
                   .merge(district, how='left', on=['district', 'use'], validate='many_to_one')
                   .set_index('row_index'))
        attached.append(matched.drop(columns=['community_id', 'district', 'use', 'as_of']))
    features = pd.concat(attached)
    assert features.index.is_unique
    return train.join(features, validate='one_to_one'), target.join(features, validate='one_to_one')


def read_reference(source, scheme, label, target, unified=False):
    name = '统一测试逐笔' if unified else f'{label}_逐笔'
    table = pd.read_csv(source / '实验产物' / f'{scheme}_{name}.csv', dtype={'community_id': str})
    by_id = table.set_index('raw_id')
    assert by_id.index.is_unique
    assert set(target.raw_id) == set(by_id.index)
    aligned = by_id.loc[target.raw_id].copy()
    np.testing.assert_allclose(aligned.price_wan, target.price_wan, atol=1e-9, rtol=0)
    for column in ('community_id', 'dealDate', 'district'):
        np.testing.assert_array_equal(aligned[column].astype('string').fillna('未知'),
                                      target[column].astype('string').fillna('未知'), err_msg=column)
    return aligned.reset_index()


def region_predictions(train, target, params, families, base_prediction, verify=False):
    train = train.assign(physical_cluster=train.physical_cluster.fillna('未知'))
    target = target.assign(physical_cluster=target.physical_cluster.fillna('未知'))
    pipe = comparison.exp.make_pipeline('LightGBM', params)
    pipe.set_params(features=comparison.WithCluster(pipe['features']))
    pipe['preprocess'].transformers.append(
        ('physical', comparison.OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['physical_cluster']))
    y = np.log(train.price_wan.to_numpy())
    encoded_train = pipe[:-1].fit_transform(train, y)
    encoded_target = pipe[:-1].transform(target)
    factory = comparison.exp.make_pipeline
    if verify:
        estimator = pipe['model'].fit(encoded_train, y)
        reconstructed = np.exp(estimator.predict(encoded_target)) * np.exp(y - estimator.predict(encoded_train)).mean()
        np.testing.assert_allclose(reconstructed, base_prediction, rtol=1e-9, atol=1e-8)

    predictions = {}
    for key in families:
        cols = list(FAMILIES[key])
        matrix = np.column_stack([encoded_train, train[cols].to_numpy(dtype=float)])
        matrix_out = np.column_stack([encoded_target, target[cols].to_numpy(dtype=float)])
        estimator = factory('LightGBM', params)['model'].fit(matrix, y)
        raw = estimator.predict(matrix_out)
        smear = np.exp(y - estimator.predict(matrix)).mean()
        prices = np.exp(raw) * smear
        assert np.isfinite(prices).all() and (prices > 0).all()
        predictions[key] = prices
    return predictions


def time_fold(source, label, families, verify=False):
    setup(source)
    frame, test, _ = comparison.v1.data(comparison.ROOT, 'time', 'LightGBM')
    if label == '测试':
        train, target = frame.loc[frame.role.ne('test')], test
    else:
        train, target = next((t, v) for name, t, v in comparison.v1.folds(frame, 'time') if name == label)
    assert train.dealDate.max() < target.dealDate.min()
    assert set(train.raw_id).isdisjoint(target.raw_id)
    reference = read_reference(source, 'time', label, target, unified=label == '测试')
    settings = json.loads((comparison.EXP / 'selected_models.json').read_text(encoding='utf-8'))['time']
    params = settings['LightGBM']['params']
    train_cluster, target_cluster = comparison.physical(train, target)
    np.testing.assert_array_equal(reference.physical_available, target_cluster.notna())
    train, target = attach_history(train, target)
    train = train.assign(physical_cluster=train_cluster)
    target = target.assign(physical_cluster=target_cluster)
    labels, test_labels = comparison.geography(train, target, 4)

    result = reference[['raw_id', 'community_id', 'dealDate', 'district', 'price_wan']].copy()
    spatial = reference[comparison.GEOP[4]].to_numpy()
    admin = reference[comparison.ADMIN_PHYS].to_numpy()
    result['baseline'] = .75 * spatial + .25 * admin
    if label == '测试':
        np.testing.assert_allclose(result.baseline, reference[comparison.HYBRID], atol=1e-9, rtol=0)
    result['space_baseline'] = spatial
    result['history_n'] = target.n.fillna(0).to_numpy(dtype=int)
    result['relative_log_premium'] = target.premium.to_numpy()
    result['raw_tier_label'] = target.raw_tier.to_numpy()
    result['premium_tier_label'] = target.premium_tier.to_numpy()
    result['base_eligible'] = False
    for key in families:
        result[f'space_{key}'] = spatial
    known = target.physical_cluster.notna().to_numpy()
    enough = target.n.ge(MIN_HISTORY).to_numpy()
    for region in range(4):
        positions = np.flatnonzero(labels == region)
        if len(positions) < comparison.MIN_ROWS:
            continue
        prediction_rows = np.flatnonzero((test_labels == region) & known & enough)
        if not len(prediction_rows):
            continue
        result.loc[prediction_rows, 'base_eligible'] = True
        forecasts = region_predictions(train.iloc[positions], target.iloc[prediction_rows], params,
                                       families, spatial[prediction_rows], verify=verify)
        for key, values in forecasts.items():
            available = target.iloc[prediction_rows][list(FAMILIES[key])].notna().all(axis=1).to_numpy()
            result.loc[prediction_rows[available], f'space_{key}'] = values[available]
        print(f'{label}: area {region} done ({len(prediction_rows):,} eligible)', flush=True)
    for key in families:
        result[key] = .75 * result[f'space_{key}'] + .25 * admin
    return result


def evaluate(frame, keys):
    actual = frame.price_wan.to_numpy()
    control = frame.baseline.to_numpy()
    return {
        key: comparison.v1.measure(actual, frame[key].to_numpy()) |
             comparison.v1.compare_bootstrap(actual, control, frame[key].to_numpy(), frame.community_id)
        for key in keys
    }


def unseen_check(source):
    frame, target, _ = comparison.v1.data(comparison.ROOT, 'community', 'LightGBM')
    training_communities = set(frame.loc[frame.role.ne('test'), 'community_id'])
    usable = target.community_id.isin(training_communities)
    assert not usable.any()
    reference = read_reference(source, 'community', '测试', target, unified=True)
    return {'historical_eligible': int(usable.sum())} | comparison.v1.measure(
        target.price_wan.to_numpy(), reference[comparison.HYBRID].to_numpy())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--comparison', type=Path, default=DEFAULT_COMPARISON)
    cli.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = cli.parse_args()
    setup(args.comparison)
    args.output.mkdir(exist_ok=True)
    database = comparison.EXP / 'experiment.db'
    fingerprint = comparison.v1.file_sha(database)
    expected = json.loads((args.comparison / '实验产物' / '运行说明.json').read_text(encoding='utf-8'))
    assert fingerprint == expected['source_database_sha256']
    locked = json.loads((args.comparison / '实验产物' / 'time_验证锁定.json').read_text(encoding='utf-8'))
    assert locked['blend'] == [comparison.GEOP[4], comparison.ADMIN_PHYS, .75]

    methods = ['baseline', *FAMILIES]
    years = ['2023', '2024']
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(time_fold, args.comparison, year, tuple(FAMILIES), True) for year in years]
        yearly = {year: job.result() for year, job in zip(years, jobs, strict=True)}
    for year, frame in yearly.items():
        frame.to_csv(args.output / f'时间验证_{year}_逐笔.csv', index=False, encoding='utf-8-sig')
    combined = pd.concat(yearly.values(), ignore_index=True)
    validation = {year: evaluate(frame, methods) for year, frame in yearly.items()}
    validation['combined'] = evaluate(combined, methods)
    np.testing.assert_allclose(validation['combined']['baseline']['mae_wan'],
                               locked['validation_mae'][comparison.HYBRID], atol=1e-9, rtol=0)

    best = min(FAMILIES, key=lambda key: validation['combined'][key]['mae_wan'])
    lock = {'selected_extension': best, 'validation': validation, 'window_months': WINDOW_MONTHS,
            'half_life_months': HALF_LIFE_MONTHS, 'minimum_history': MIN_HISTORY, 'prior_weight': PRIOR_WEIGHT,
            'gate': 'Selected extension lowers pooled time-validation MAE and paired test delta MAE CI lies below zero.'}
    comparison.v1.dump(args.output / '验证锁定.json', lock)
    print('Validation locked:', best, {key: round(validation['combined'][key]['mae_wan'], 4)
                                       for key in methods}, flush=True)

    # The reference-only control is carried forward to isolate the price signal.
    test_families = tuple(dict.fromkeys((best, 'district_reference')))
    final = time_fold(args.comparison, '测试', test_families, True)
    assert len(final) == expected['split_rows']['time']
    final.to_csv(args.output / '后续成交测试_逐笔.csv', index=False, encoding='utf-8-sig')
    test_groups = [
        ('all', final), ('actual_400_plus', final.loc[final.price_wan.ge(400)]),
        ('industrial_park', final.loc[final.district.eq('苏州工业园区')]),
        ('history_eligible', final.loc[final.base_eligible]), ('history_fallback', final.loc[~final.base_eligible]),
        ('history_3_to_9', final.loc[final.history_n.between(3, 9)]),
    ]
    metrics = {key: evaluate(group, ('baseline', *test_families)) for key, group in test_groups}
    result = metrics['all'][best]
    selected_signal = ('history_log_count', 'district_log_unit', *FAMILIES[best][2:])
    has_price_signal = best != 'district_reference'
    included = (has_price_signal and validation['combined'][best]['mae_wan'] <
                validation['combined']['baseline']['mae_wan'] and result['bootstrap_hi'] < 0)
    unseen = unseen_check(args.comparison)
    assert unseen['n'] == expected['split_rows']['community']
    assert comparison.v1.file_sha(database) == fingerprint
    tier_support = final.loc[final.base_eligible, ['raw_tier_label', 'premium_tier_label']]
    for column in tier_support:
        assert tier_support[column].dropna().isin([0, 1, 2]).all()
    versus_reference = comparison.v1.compare_bootstrap(
        final.price_wan.to_numpy(), final.district_reference.to_numpy(), final[best].to_numpy(),
        final.community_id)
    comparison.v1.dump(args.output / '溢价实验结果.json', lock | {
        'report_gate_passed': bool(included), 'test': metrics, 'unseen_neighborhood': unseen,
        'selected_vs_reference_only': versus_reference,
        'source_database_sha256': fingerprint, 'features_selected': selected_signal,
        'frozen_test_cutoff': final.dealDate.min(), 'test_history_eligible': int(final.base_eligible.sum()),
        'test_tier_available': {column: int(tier_support[column].notna().sum()) for column in tier_support},
    })
    print('Final result:', best, result, 'include:', included, flush=True)


if __name__ == '__main__':
    main()
