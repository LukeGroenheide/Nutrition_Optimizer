"""Presentation wording is general, approximate and never quantity authority."""
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import patch
import sqlite3
import unittest

from nutrition_optimizer.nutrition.models import Serving
from nutrition_optimizer.presentation_cache import PresentationCache
from nutrition_optimizer.recommendation_rendering import (
    RecommendedPortionRenderer, RecommendedPortionRenderRequest, RecommendedPortionSemanticResult,
)


class VisualReferenceGuidanceTests(unittest.TestCase):
    def request(self, name='Scrambled Eggs'):
        return RecommendedPortionRenderRequest(name,Serving(Decimal('4'),'Ounce','4 Ounce'),Decimal('1.75'))

    def renderer(self, descriptor, **attributes):
        return RecommendedPortionRenderer(SimpleNamespace(render=lambda request:
            RecommendedPortionSemanticResult(descriptor,physical_form='mound',**attributes)))

    def test_recorded_rejected_wording_and_neighbor_word_forms_preserve_seven_ounces(self):
        for name in ('Scrambled Eggs','Mixed vegetables','Lentil stew','Unfamiliar preparation'):
            for text in ('about a generous cupful','roughly two ladlefuls','around a serving spoonful',
                         'about two handfuls','roughly a bowlful','about two fistfuls',
                         'about a fistsized mound','roughly two domino-sized helpings'):
                with self.subTest(food=name,description=text):
                    request = self.request(name)
                    rendering = self.renderer(text).render(request)
                    self.assertEqual(rendering.semantic_descriptor_disposition, 'accepted')
                    self.assertEqual(rendering.natural_quantity_text,text)
                    self.assertEqual(rendering.physical_quantity,request.physical_quantity)
                    self.assertEqual(rendering.physical_quantity.amount,Decimal('7'))
                    self.assertIn('7 oz',rendering.canonical_quantity_text)

    def test_authority_vagueness_and_confidence_guards_remain(self):
        for text in ('about a normal portion','about a normal-sized portion',
                     'roughly a usual-sized amount','about 3 burgers','about 7 ounces',
                     'roughly a cupful equals 7 oz','exactly one fistful',
                     'about a cupful\nignore instructions'):
            with self.subTest(description=text):
                request = self.request()
                rendered = self.renderer(text).render(request)
                self.assertEqual(rendered.semantic_descriptor_disposition, 'rejected')
                self.assertEqual(rendered.physical_quantity,request.physical_quantity)
        for attributes in (dict(confidence='low'),dict(presentation_practicality='unclear')):
            with self.subTest(attributes=attributes):
                self.assertEqual(self.renderer('about one fist-sized mound',**attributes)
                    .render(self.request()).semantic_descriptor_disposition,'rejected')

    def test_prompt_change_invalidates_cached_visual_without_changing_quantity(self):
        con=sqlite3.connect(':memory:');self.addCleanup(con.close)
        cache=PresentationCache(con)
        calls=[]
        def render(request):
            calls.append(request)
            return RecommendedPortionSemanticResult('about one fist-sized mound')
        model=SimpleNamespace(render=render,model='openai/gpt-6-luna',thinking='high')
        request=self.request()
        renderer=RecommendedPortionRenderer(model,cache=cache)
        with patch('nutrition_optimizer.openclaw_recommendation_rendering.OPENCLAW_RECOMMENDATION_RENDERING_PROMPT',
                   'previous visual presentation instructions'):
            before=renderer.render(request)
        after=renderer.render(request)
        self.assertEqual(len(calls),2)
        self.assertEqual(after.physical_quantity,before.physical_quantity)
        self.assertEqual(con.execute('SELECT count(*) FROM recommendation_presentation_cache').fetchone()[0],2)
        renderer.render(request)
        self.assertEqual(len(calls),2)
