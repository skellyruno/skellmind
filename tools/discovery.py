"""Finite-difference rule discovery with a frozen qualification suffix."""


def _levels(values, order):
    rows=[list(values)]
    for _ in range(order):
        rows.append([b-a for a,b in zip(rows[-1],rows[-1][1:])])
    return rows


def discover(prefix, qualification, count=1):
    if not 6 <= len(prefix) <= 64 or not 3 <= len(qualification) <= 64 or not 1 <= count <= 16:
        raise ValueError('discovery bounds')
    if any(type(v) is not int or abs(v)>10**15 for v in (*prefix,*qualification)):
        raise ValueError('integer domain')
    selected=None
    for order in range(5):
        rows=_levels(prefix,order)
        if len(rows[-1])>=2 and len(set(rows[-1]))==1:
            selected=order;break
    if selected is None:
        return None
    state=[row[-1] for row in _levels(prefix,selected)]
    def advance():
        for i in range(selected-1,-1,-1):state[i]+=state[i+1]
        if abs(state[0])>10**18:raise OverflowError('prediction bounds')
        return state[0]
    if [advance() for _ in qualification]!=list(qualification):
        return None
    return {'order':selected,'predictions':[advance() for _ in range(count)],'assumption':'constant finite difference; other rules may fit','qualification_cases':len(qualification)}
