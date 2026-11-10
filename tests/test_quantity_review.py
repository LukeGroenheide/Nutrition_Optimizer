"""Concrete reproductions for the report-only quantity review findings."""
from datetime import timedelta,datetime
from decimal import Decimal
from threading import Barrier,Thread
from unittest.mock import patch
import unittest
from fractions import Fraction

from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
from nutrition_optimizer.presentation_binding import PresentationBinding,PresentationKind,freeze_presentation
from tests.test_reportable_quantity import QuantityFixture,UNITS
from tests.test_meal_report_world import DAY,T0,menu_food
from tests.test_food_resolution import mapped,menu_day


class ReviewRegressions(QuantityFixture):
    def test_report_cannot_silently_drop_information_only_root_candidates(self):
        from tests.test_semantic_continuity import quantity
        name=UNITS['sticks'][0];self.save(name)
        self.output(name,quantity('recommendation_relative','3/4',None,'25% less'))
        valid=self.runner.payload
        def invalid(world):
            output=valid(world);output['candidate_ids']=output['references'][0]['candidate_ids'];return output
        self.runner.payload=invalid
        reply=self.send('25% less than the recommendation. That is all.','bad-root')
        self.assertIn('unchanged',reply)
        self.assertFalse(self.state.list_active_meal_report_drafts('report-world-chat'))
        self.assertFalse(self.store.pending('report-world-chat'));self.assertFalse(self.f.intake())
        diagnostic=self.f.catalog._connection.execute("SELECT category FROM meal_report_continuation_diagnostics WHERE source_event_id='bad-root'").fetchone()
        self.assertEqual(diagnostic[0],'schema_invalid_decision')

    def test_fractional_official_recommendation_exposes_exact_whole_item(self):
        from nutrition_optimizer.quantity_units import authoritative_decimal
        food=self.f.fixture.resolved(UNITS['sticks'][0]);amount=authoritative_decimal(Fraction(1,3))
        binding=freeze_presentation(food,amount,'one toasted grain stick',PresentationKind.EXACT_AUTHORITATIVE)
        self.assertEqual(binding.units[0].recommended_quantity,Fraction(1))

    def test_unknown_source_unit_is_descriptive_and_has_no_reverse_units(self):
        raw=menu_food(33000,'Shared Platter',quantity='1',unit='Platter')
        self.f.catalog.synchronize_fd_refresh(mapped(menu_day(DAY,1,'Breakfast',((raw,'Test'),))),requested_start=DAY,requested_end=DAY,observed_at=T0)
        food=self.f.fixture.resolved('Shared Platter')
        binding=freeze_presentation(food,Decimal(1),'a shared platter',PresentationKind.EXACT_AUTHORITATIVE)
        self.assertEqual(binding.kind,PresentationKind.DESCRIPTIVE_ONLY)
        self.assertEqual(binding.units,())

    def test_persisted_native_unit_does_not_inherit_new_vocabulary(self):
        binding=self.item(UNITS['sticks'][0]).presentation_binding
        saved=binding.to_json()
        from nutrition_optimizer import quantity_units
        names=dict(quantity_units._COUNT_NAMES,each=('serving-line item','serving-line items'))
        with patch.object(quantity_units,'_COUNT_NAMES',names):
            loaded=PresentationBinding.from_json(saved)
        self.assertEqual(loaded.to_json(),saved)
        self.assertEqual(loaded.units,binding.units)

    def test_generic_snapshot_upsert_is_atomic_for_two_observers(self):
        # Force the SELECT/INSERT window for a generic immutable recipe key.
        food=self.f.fixture.resolved(UNITS['cups'][0]);signature='synthetic-shared-snapshot'
        barrier=Barrier(2);results=[];errors=[]
        class Cursor:
            def __init__(self,cursor):self.cursor=cursor
            def fetchone(self):
                row=self.cursor.fetchone()
                if row is None:barrier.wait(10)
                return row
        class Connection:
            def __init__(self,connection):self.connection=connection
            def __getattr__(self,name):return getattr(self.connection,name)
            def __enter__(self):self.connection.__enter__();return self
            def __exit__(self,*args):return self.connection.__exit__(*args)
            def execute(self,sql,params=()):
                cursor=self.connection.execute(sql,params)
                return Cursor(cursor) if 'SELECT snapshot_id, first_observed_at' in sql and signature in params else cursor
        def observe(at):
            try:
                with OfficialNutritionCatalog(self.f.catalog.path) as cat:
                    original=cat._connection;cat._connection=Connection(original)
                    try:results.append(cat.store(food.record,content_signature=signature,observed_at=at,source_identifier=food.source_identifier).outcome)
                    finally:cat._connection=original
            except Exception as error:errors.append(error)
        threads=[Thread(target=observe,args=(T0+timedelta(seconds=s),)) for s in (-1,2)]
        for thread in threads:thread.start()
        for thread in threads:thread.join(15)
        self.assertFalse(any(t.is_alive() for t in threads));self.assertFalse(errors,errors)
        self.assertEqual(sorted(results),['new_version','unchanged'])
        rows=self.f.catalog._connection.execute('SELECT first_observed_at,last_observed_at FROM nutrition_snapshots WHERE content_signature=?',(signature,)).fetchall()
        self.assertEqual(len(rows),1)
        self.assertEqual(tuple(datetime.fromisoformat(v) for v in rows[0]),(T0-timedelta(seconds=1),T0+timedelta(seconds=2)))
