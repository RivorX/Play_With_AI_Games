"""IL parameter groups shared by training and optimizer tuning probes."""


def build_il_optimizer_param_groups(
    named_params,
    base_lr,
    value_head_lr_factor,
    *,
    no_decay_bias_norm=False,
):
    """Create the optimizer groups used by both IL training and tuning probes."""
    named_params = list(named_params)
    base_lr = float(base_lr)
    value_head_lr_factor = float(value_head_lr_factor)
    beta_params = [param for name, param in named_params if name.endswith('.beta')]
    beta_ids = {id(param) for param in beta_params}
    value_head_params = [
        param
        for name, param in named_params
        if id(param) not in beta_ids and ('value_' in name or 'moves_left_' in name)
    ]
    value_head_ids = {id(param) for param in value_head_params}
    other_params = [
        param
        for _, param in named_params
        if id(param) not in beta_ids and id(param) not in value_head_ids
    ]

    if no_decay_bias_norm:
        def _is_no_decay(name, param):
            lowered = name.lower()
            return (
                param.ndim < 2
                or lowered.endswith(('.bias', '_bias', 'bias'))
            )

        regular_params = [
            (name, param)
            for name, param in named_params
            if id(param) not in beta_ids
        ]
        no_decay_ids = {
            id(param)
            for name, param in regular_params
            if _is_no_decay(name, param)
        } | beta_ids
        all_param_ids = {id(param) for _, param in named_params}
        decay_ids = all_param_ids - no_decay_ids
        beta_value_ids = {
            id(param)
            for name, param in named_params
            if id(param) in beta_ids and ('value_' in name or 'moves_left_' in name)
        }
        value_ids = value_head_ids | beta_value_ids
        other_decay = [
            param for name, param in named_params
            if id(param) in decay_ids and id(param) not in value_ids
        ]
        other_no_decay = [
            param for name, param in named_params
            if id(param) in no_decay_ids and id(param) not in value_ids
        ]
        value_decay = [
            param for name, param in named_params
            if id(param) in decay_ids and id(param) in value_ids
        ]
        value_no_decay = [
            param for name, param in named_params
            if id(param) in no_decay_ids and id(param) in value_ids
        ]

        def _group(params, lr, multiplier, weight_decay=None):
            if not params:
                return None
            group = {'params': params, 'lr': lr, 'lr_multiplier': multiplier}
            if weight_decay is not None:
                group['weight_decay'] = weight_decay
            return group

        groups = []
        if value_head_lr_factor != 1.0:
            groups.extend(
                group for group in (
                    _group(other_decay, base_lr, 1.0),
                    _group(other_no_decay, base_lr, 1.0, 0.0),
                    _group(value_decay, base_lr * value_head_lr_factor, value_head_lr_factor),
                    _group(value_no_decay, base_lr * value_head_lr_factor, value_head_lr_factor, 0.0),
                ) if group is not None
            )
            return groups
        regular_decay = [param for _, param in named_params if id(param) in decay_ids]
        regular_no_decay = [param for _, param in named_params if id(param) in no_decay_ids]
        groups.extend(group for group in (
            _group(regular_decay, base_lr, 1.0),
            _group(regular_no_decay, base_lr, 1.0, 0.0),
        ) if group is not None)
        return groups

    if not beta_params:
        if value_head_lr_factor != 1.0:
            return [
                {'params': other_params, 'lr': base_lr, 'lr_multiplier': 1.0},
                {
                    'params': value_head_params,
                    'lr': base_lr * value_head_lr_factor,
                    'lr_multiplier': value_head_lr_factor,
                },
            ]
        return [{
            'params': [param for _, param in named_params],
            'lr': base_lr,
            'lr_multiplier': 1.0,
        }]

    if value_head_lr_factor != 1.0:
        beta_value_params = [
            param
            for name, param in named_params
            if id(param) in beta_ids and ('value_' in name or 'moves_left_' in name)
        ]
        beta_value_ids = {id(param) for param in beta_value_params}
        beta_other_params = [
            param
            for _, param in named_params
            if id(param) in beta_ids and id(param) not in beta_value_ids
        ]
        groups = []
        if other_params:
            groups.append({'params': other_params, 'lr': base_lr, 'lr_multiplier': 1.0})
        if value_head_params:
            groups.append({
                'params': value_head_params,
                'lr': base_lr * value_head_lr_factor,
                'lr_multiplier': value_head_lr_factor,
            })
        if beta_other_params:
            groups.append({
                'params': beta_other_params,
                'lr': base_lr,
                'lr_multiplier': 1.0,
                'weight_decay': 0.0,
            })
        if beta_value_params:
            groups.append({
                'params': beta_value_params,
                'lr': base_lr * value_head_lr_factor,
                'lr_multiplier': value_head_lr_factor,
                'weight_decay': 0.0,
            })
        return groups

    return [
        {
            'params': other_params + value_head_params,
            'lr': base_lr,
            'lr_multiplier': 1.0,
        },
        {
            'params': beta_params,
            'lr': base_lr,
            'lr_multiplier': 1.0,
            'weight_decay': 0.0,
        },
    ]
