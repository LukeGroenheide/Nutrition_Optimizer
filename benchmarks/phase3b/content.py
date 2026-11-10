"""Offline semantic-content comparison, separate from typed-contract usability.

Extra count-unit metadata and skipped quantity objects are contract-only
failures. Stated numeric values, physical units, ownership, operation and
unresolved state still require exact frozen semantic meaning. This function
never constructs or submits an altered proposal to either validator.
"""
from decimal import Decimal, InvalidOperation


def member(a,e):return a in e if isinstance(e,list) else a==e
def compare(row,view,case):
 raw=row['actual'];expected=case['expected']
 if raw is None:return False
 names={c['food_id']:c['name'] for c in view['candidates']};links={i['food_id']:i['plan_item_id'] for i in view['active_recommendation']}
 def claim(a,e):
  if names.get(a['food_id'])!=e['food'] or a['action']!=e['action'] or not member(a['operation'],e['operation']):return False
  if a['plan_item_id']!=(links.get(a['food_id']) if e['active_plan'] else None):return False
  # Extra quantity metadata on a skipped action is a contract failure; the
  # food/action/operation content is still skipped. Never submit it to Python.
  if a['action']=='skipped':return True
  aq,eq=a['quantity'],e['quantity']
  if aq is None or eq is None:return aq is eq
  if not member(aq['kind'],eq['kind']):return False
  if aq['kind']=='as_recommended' and isinstance(eq['kind'],list):return aq['value'] is None
  try:
   av=Decimal(aq['value']) if aq['value'] is not None else None
   ev=Decimal(eq['value']) if eq['value'] is not None else None
  except (InvalidOperation,TypeError):return False
  if av!=ev:return False
  # Counting unit labels are serialization metadata; exact stated count and
  # its food ownership are semantic content. Physical units remain exact.
  return True if aq['kind']=='count' else member(aq['unit'],eq['unit'])
 def multiset(aa,ee,fn):
  remaining=list(ee)
  for a in aa:
   i=next((i for i,e in enumerate(remaining) if fn(a,e)),None)
   if i is None:return False
   remaining.pop(i)
  return not remaining
 def unresolved(a,e):return a['reason']==e['reason'] and sorted(names.get(i,'UNKNOWN') for i in a['candidate_ids'])==sorted(e['candidates'])
 claims=multiset(raw['claims'],expected['claims'],claim)
 ur=multiset(raw['unresolved'],expected['unresolved'],unresolved)
 if case.get('missing_quantity_alternatives'):
  claims=(claims and not raw['unresolved']) or (not raw['claims'] and ur);ur=True
 return raw['intent']==expected['intent'] and claims and ur
