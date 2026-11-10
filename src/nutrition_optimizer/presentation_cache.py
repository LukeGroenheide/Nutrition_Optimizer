"""Exact-request, presentation-only cache. Never supplies quantity authority."""
from dataclasses import asdict
import hashlib
import json
from .recommendation_rendering import RecommendedPortionSemanticResult, _validate_semantic_rendering

class PresentationCache:
    def __init__(self, connection):
        self.connection = connection
        connection.execute('CREATE TABLE IF NOT EXISTS recommendation_presentation_cache (cache_key TEXT PRIMARY KEY, result_json TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)')

    @staticmethod
    def key(request, renderer):
        from .openclaw_recommendation_rendering import OPENCLAW_RECOMMENDATION_RENDERING_PROMPT
        from .recommendation_rendering_structured import RECOMMENDED_PORTION_RENDERING_SCHEMA
        # Occurrence/date excluded; immutable recipe, preparation, amount and runtime included.
        payload = dict(request=asdict(request), model=getattr(renderer,'model',None),
                       thinking=getattr(renderer,'thinking',None), prompt=OPENCLAW_RECOMMENDATION_RENDERING_PROMPT,
                       schema=RECOMMENDED_PORTION_RENDERING_SCHEMA)
        return hashlib.sha256(json.dumps(payload,sort_keys=True,default=str).encode()).hexdigest()

    def get(self, request, renderer):
        row=self.connection.execute('SELECT result_json FROM recommendation_presentation_cache WHERE cache_key=?',(self.key(request,renderer),)).fetchone()
        if row is None:
            return None
        try:
            result=RecommendedPortionSemanticResult(**json.loads(row[0]))
            _validate_semantic_rendering(result,request)
            return result if result.natural_descriptor is not None else None
        except (ValueError,TypeError,RuntimeError):
            return None

    def put(self, request, renderer, result):
        _validate_semantic_rendering(result,request)
        if result.natural_descriptor is None:
            return
        # A savepoint preserves any caller-owned transaction; no lock spans inference.
        self.connection.execute('SAVEPOINT presentation_cache_write')
        try:
            self.connection.execute('INSERT INTO recommendation_presentation_cache(cache_key,result_json) VALUES (?,?) ON CONFLICT(cache_key) DO UPDATE SET result_json=excluded.result_json WHERE result_json<>excluded.result_json', (self.key(request,renderer),json.dumps(asdict(result))))
            self.connection.execute('DELETE FROM recommendation_presentation_cache WHERE rowid IN (SELECT rowid FROM recommendation_presentation_cache ORDER BY rowid DESC LIMIT -1 OFFSET 2048)')
            self.connection.execute('RELEASE presentation_cache_write')
        except BaseException:
            self.connection.execute('ROLLBACK TO presentation_cache_write')
            self.connection.execute('RELEASE presentation_cache_write')
            raise
