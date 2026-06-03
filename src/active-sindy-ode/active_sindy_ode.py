import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats.qmc import LatinHypercube
import pysindy as ps
import copy


def lorenz_ode(t, x, sigma, rho, beta):
    """Lorenz system ODEs."""
    return [sigma * (x[1] - x[0]), x[0] * (rho - x[2]) - x[1], x[0] * x[1] - beta * x[2]]


def get_true_lorenz_coeffs(feature_names_in_library, lorenz_params, feature_names, n_dims):
    """Generates the true Lorenz coefficient matrix."""
    sigma, rho, beta = lorenz_params
    true_coeffs_map = {
        'x': {'y': sigma, 'x': -sigma},
        'y': {'x': rho, 'x z': -1.0, 'y': -1.0},
        'z': {'x y': 1.0, 'z': -beta},
    }
    n_features = len(feature_names_in_library)
    true_coefficient_matrix = np.zeros((n_dims, n_features))
    try:
        feature_indices = {name: i for i, name in enumerate(feature_names_in_library)}
    except TypeError:
        return None
    for i, target_var in enumerate(feature_names):
        coeffs_for_target = true_coeffs_map.get(target_var, {})
        for term, coeff_val in coeffs_for_target.items():
            if term in feature_indices:
                true_coefficient_matrix[i, feature_indices[term]] = coeff_val
    return true_coefficient_matrix


def calculate_rms(signal):
    """Calculates the Root Mean Square of a signal."""
    if signal is None or signal.size == 0:
        return 0.0
    return np.sqrt(np.mean(signal**2))


def sample_candidates(n, iteration, n_dims, state_bounds):
    sampler = LatinHypercube(d=n_dims, seed=iteration)
    return state_bounds[:, 0] + (state_bounds[:, 1] - state_bounds[:, 0]) * sampler.random(n=n)


def run_active_learning(x_init, t_init, params):

    print("\nStarting active learning")
    x_train_list = copy.deepcopy(x_init)
    t_train_list = copy.deepcopy(t_init)

    total_data_points = sum(len(t) for t in t_train_list)
    coef_mad_history = []
    coef_estimated_history = []
    data_points_history = [total_data_points]
    converged = False
    model = None
    sparsity_last_iteration = params['n_dims'] * params['library'].size
    sparsity_equal_itcount = 0

    points_ic = []
    points_ic.append(params['initial_conditions_lhs'])

    num_points_query = int(round((params['t_span_query'][1] - params['t_span_query'][0]) / params['dt'])) + 1
    t_eval_query = np.linspace(params['t_span_query'][0], params['t_span_query'][1], num_points_query)

    for iteration in range(params['max_iter']):

        if iteration % 10 == 0:
            print(f"\nActive iteration {iteration + 1}/{params['max_iter']}")

        current_ensemble_optimizer = ps.EnsembleOptimizer(
            params['base_optimizer'], bagging=True, n_models=params['n_ensemble'],
            replace=False, library_ensemble=True,
        )
        model = ps.SINDy(
            optimizer=current_ensemble_optimizer,
            feature_library=params['library'],
            differentiation_method=params['diff_method'],
            feature_names=params['feature_names'],
        )
        model.fit(x_train_list, t=t_train_list, multiple_trajectories=True, quiet=True)

        coeffs_estimated = np.median(np.array(model.optimizer.coef_list), axis=0)
        # np.count_nonzero order does not matter; only measures how many coefficients differ from 0
        sparsity = np.count_nonzero(coeffs_estimated)

        if sparsity == sparsity_last_iteration:
            sparsity_equal_itcount += 1
        else:
            sparsity_equal_itcount = 0

        coef_mad = np.median(np.abs(np.array(model.optimizer.coef_list) - coeffs_estimated), axis=0)

        # rel_mad < 0.1 → coefficients vary less than 10% of their estimated value
        # rel_mad < 0.2 → looser, tolerates 20% variation
        rel_mad = 100 * (coef_mad / (np.abs(coeffs_estimated) + 1e-6))
        max_mad = max(np.max(rel_mad, axis=1))

        if sparsity_equal_itcount >= params['patience'] and max_mad <= params['conv_thresh_coef']:
            converged = True
        else:
            sparsity_last_iteration = sparsity

        coef_mad_history.append(rel_mad)
        coef_estimated_history.append(coeffs_estimated)

        if converged:
            data_points_history.append(total_data_points)
            break

        coef_list = model.optimizer.coef_list

        candidate_points = sample_candidates(
            n=params['n_candidates'], iteration=iteration,
            n_dims=params['n_dims'], state_bounds=params['state_bounds'],
        )
        # Remove candidates too close to already-sampled ICs
        last_points_ic = [row.tolist() for arr in points_ic for row in (arr if arr.ndim == 2 else [arr])]
        mask = ~np.any(np.all(np.isclose(candidate_points[:, None], last_points_ic, atol=1e-2), axis=2), axis=1)
        candidate_points = candidate_points[mask]

        while len(candidate_points) < params['n_candidates']:
            needed = params['n_candidates'] - len(candidate_points)
            new_points = sample_candidates(
                needed, iteration * 10,
                n_dims=params['n_dims'], state_bounds=params['state_bounds'],
            )
            mask = ~np.any(np.all(np.isclose(new_points[:, None], candidate_points, atol=1e-2), axis=2), axis=1)
            candidate_points = np.vstack([candidate_points, new_points[mask]])

        # The IC is evaluated as a single point (not a trajectory) for library feature uncertainty
        try:
            candidate_features = model.feature_library.transform(candidate_points)
            all_preds = np.zeros((len(coef_list), params['n_candidates'], params['n_dims']))
            valid_model_count = 0
            expected_features = candidate_features.shape[1]
            for i, c in enumerate(coef_list):
                if c.shape == (params['n_dims'], expected_features):
                    all_preds[i, :, :] = candidate_features @ c.T
                    valid_model_count += 1
            if valid_model_count > 1:
                variance = np.var(all_preds[:valid_model_count, :, :], axis=0)
                uncertainties = np.sum(variance, axis=1)
        except Exception as e:
            print(f"Error calculating uncertainty: {e}")
            uncertainties = None

        query_idx = np.argmax(uncertainties)
        query_point_ic = candidate_points[query_idx]

        integrator_keywords = dict(method='LSODA', rtol=1e-12, atol=1e-12, max_step=1e-3)
        sol_query = solve_ivp(
            lorenz_ode, params['t_span_query'], query_point_ic,
            t_eval=t_eval_query, args=params['lorenz_params'], **integrator_keywords,
        )

        if sol_query.status == 0 and sol_query.y.shape[1] == len(t_eval_query):
            x_query = sol_query.y.T

            rms_signal_query = calculate_rms(x_query)
            noise_std_dev_query = rms_signal_query * params['relative_noise_factor']
            noise_query = np.random.normal(0, noise_std_dev_query, size=x_query.shape)
            new_x = x_query + noise_query

            new_t = sol_query.t
            x_train_list.append(new_x)
            t_train_list.append(new_t)
            total_data_points += len(new_t)
        else:
            print(f"  Warning: Solver failed for query point {iteration+1}. Data not added.")

        data_points_history.append(total_data_points)
        points_ic.append(query_point_ic)

    if not converged:
        print(f"(Finished due to reaching max iterations: {params['max_iter']})")
    if model is not None:
        print("\nFinal model found (Active learning):")
        model.print(precision=4)
    else:
        print("\nNo successful model found during Active Learning run.")

    return coef_mad_history, coef_estimated_history, points_ic
