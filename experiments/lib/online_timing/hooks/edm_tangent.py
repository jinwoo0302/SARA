def to_denoised(output, x_t, sigma, prediction_type):
    if prediction_type == 'epsilon':
        return x_t - sigma * output
    elif prediction_type == 'v_prediction':
        return output * (-sigma / (sigma ** 2 + 1) ** 0.5) + x_t / (sigma ** 2 + 1)
    elif prediction_type == 'flow_matching':
        return x_t - sigma * output
    else:
        return x_t - sigma * output


def to_edm_tangent(output, x_t, sigma, prediction_type):
    denoised = to_denoised(output, x_t, sigma, prediction_type)
    if abs(sigma) < 1e-8:
        return output
    return (x_t - denoised) / sigma


def get_prediction_type(scheduler):
    pred_type = getattr(scheduler.config, 'prediction_type', None)
    if pred_type is None:
        sched_name = type(scheduler).__name__
        if 'FlowMatch' in sched_name:
            pred_type = 'flow_matching'
        else:
            pred_type = 'epsilon'
    return pred_type
