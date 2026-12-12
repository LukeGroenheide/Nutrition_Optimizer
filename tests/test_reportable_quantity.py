"""Generic unit authority through the real coordinator, SQLite and confirmation."""
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
import hashlib
import json
import unittest
import threading

from nutrition_optimizer.durable_state import DurableMealState
from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
from nutrition_optimizer.meal_report import PlannedMealItem
from nutrition_optimizer.meal_report_proposal import MealReportProposalStore
from nutrition_optimizer.openclaw_whole_message_report import OpenClawWholeMessageReportInterpreter,PILOT_MODEL_REF
from nutrition_optimizer.presentation_binding import PresentationBinding,PresentationKind,freeze_presentation
from nutrition_optimizer.quantity_units import authoritative_decimal
from nutrition_optimizer.serving_presentation import ServingPresentationCalibration
from nutrition_optimizer.recommendation_rendering import format_meal_message
from tests import test_semantic_report_pilot as pilot
from tests.test_semantic_continuity import ContinuityFixture,quantity,reference,decision,stable
from tests.test_semantic_continuation import Runner,context,food
from tests.test_meal_report_world import DAY,T0,CHAT,menu_food
from tests.test_food_resolution import mapped,menu_day


UNITS={
    'sticks':('Toasted Grain Sticks','3','Each'),
    'slices':('Multigrain Bread','2','Slice'),
    'patties':('Vegetable Patties','1','Each'),
    'pieces':('Baked Savory Pieces','3','Piece'),
    'whole_items':('Whole Rolls','2','Each'),
    'cups':('Tomato Soup','0.5','Cup'),
    'scoops':('Cottage Cheese','0.5','Scoop'),
    'tablespoons':('Fruit Spread','2','Tablespoon'),
    'teaspoons':('Seed Spread','1','Teaspoon'),
    'fractional_each':('Mini Bites','0.5','Each'),
    'weight':('Braised Vegetables','4','Ounce'),
}
RELATIVE={'recommended':('1',Fraction(1)),'half':('1/2',Fraction(1,2)),
          'third':('1/3',Fraction(1,3)),'quarter':('1/4',Fraction(1,4)),
          'one_and_half':('3/2',Fraction(3,2)),'twice':('2',Fraction(2)),
          'percent_more':('5/4',Fraction(5,4)),'percent_less':('3/4',Fraction(3,4))}


class QuantityFixture(ContinuityFixture):
    def setUp(self):
        self.f=pilot.SemanticReportPilotTests('test_recommended_eggs_use_exact_frozen_amount_without_ounces')
        self.f.setUp();self.addCleanup(self.f.doCleanups)
        foods=[(menu_food(31000+i,n,quantity=q,unit=u),'Unit Station') for i,(n,q,u) in enumerate(UNITS.values())]
        foods.extend((menu_food(i,n,quantity=q,unit=u),'Grill') for i,n,q,u in [
            (32000,'French Toast Sticks','3','Each'),(32001,'Scrambled Eggs','4','Ounce'),
            (32002,"Potatoes O'Brien",'3','Ounce'),(32003,'Pork Sausage Patties','1','Each'),
            (32004,'Vegan Sausage Patties','1','Each'),(32005,'Observed Grain Bowl','5','Ounce')])
        self.f.catalog.synchronize_fd_refresh(mapped(menu_day(DAY,1,'Breakfast',tuple(foods))),requested_start=DAY,requested_end=DAY,observed_at=T0)
        self.state=self.f.state;self.store=MealReportProposalStore(self.state)
        self.runner=Runner(lambda w:decision(context(w)))
        self.interpreter=OpenClawWholeMessageReportInterpreter('/test/openclaw',runner=self.runner,model_ref=PILOT_MODEL_REF)
        self.counter=0

    def item(self,name,amount='2',descriptive=None,calibration=None):
        f=self.f.fixture.resolved(name);q=Decimal(amount)
        display=descriptive or f'{f.record.serving.quantity*q} {f.record.serving.unit} of {name.lower()}'
        kind=PresentationKind.DESCRIPTIVE_ONLY if descriptive else PresentationKind.EXACT_AUTHORITATIVE
        if calibration is not None:kind=PresentationKind.CALIBRATED_VISUAL
        return PlannedMealItem(f,q,display,presentation_binding=freeze_presentation(f,q,display,kind,calibration))

    def save(self,name,amount='2',**kwargs):
        return self.f.save(self.item(name,amount,**kwargs))

    def output(self,name,q,*,existing=False,operation='state',scope='complete'):
        def build(w):
            c=context(w);item=next(i for i in c['active_recommendation'] if i['name']==name)
            semantic=q(c,item) if callable(q) else q
            return decision(c,[reference(c,[name],wording=name,planned=item['plan_item_id'],q=semantic,
                existing=stable(c,name) if existing else None,operation=operation)],scope=scope)
        self.runner.payload=build

    def unit_quantity(self,value,kind=None,text=None):
        def select(c,item):
            unit=next(u for u in item['reportable_units'] if kind is None or u['classification']==kind)
            return quantity('presentation_unit',str(value),unit['unit_id'],text or str(value))
        return select


class UnitMatrixTests(QuantityFixture):
    def scenario(self,label,factor):
        name,serving,_=UNITS[label];self.save(name)
        # Fixed count for count units, fractional values for household units.
        recommended=Fraction(Decimal(serving))*2
        amount=recommended*factor
        if label in {'sticks','pieces'}:amount={Fraction(1,2):Fraction(2),Fraction(1):Fraction(6),Fraction(3,2):Fraction(9)}[factor]
        self.output(name,self.unit_quantity(amount))
        self.send(f'I ate {amount} {label}. That is all.','report')
        pending=self.store.pending(CHAT);self.assertEqual(len(pending),1)
        self.assertFalse(self.f.intake())
        expected=authoritative_decimal(amount/Fraction(Decimal(serving)))
        self.assertEqual(Decimal(pending[0].payload['planned'][0]['official_servings']),expected)
        frozen=pending[0].payload_json;calls=len(self.runner.calls)
        self.send('yes','yes');self.send('yes','yes')
        self.assertEqual(len(self.runner.calls),calls)
        self.assertEqual(len(self.f.intake()),1)
        self.assertEqual(self.f.intake()[0].official_servings,expected)
        self.assertEqual(self.store.load(pending[0].proposal_revision_id).payload_json,frozen)


def unit_case(label,factor):
    def test(self):self.scenario(label,factor)
    return test
for label in UNITS:
    for name,factor in [('below',Fraction(1,2)),('equal',Fraction(1)),('above',Fraction(3,2))]:
        setattr(UnitMatrixTests,f'test_{label}_{name}',unit_case(label,factor))


class RelativeMatrixTests(QuantityFixture):
    def scenario(self,label,relative):
        name,_,_=UNITS[label];self.save(name)
        value,factor=RELATIVE[relative]
        self.output(name,quantity('recommendation_relative',value,None,relative))
        self.send(f'I ate {relative} the recommendation. That is all.','report')
        p=self.store.pending(CHAT)[0];expected=authoritative_decimal(Fraction(2)*factor)
        self.assertEqual(Decimal(p.payload['planned'][0]['official_servings']),expected)
        self.assertFalse(self.f.intake());calls=len(self.runner.calls)
        self.send('yes','yes');self.assertEqual(len(self.runner.calls),calls)
        self.assertEqual(self.f.intake()[0].official_servings,expected)


for label in ['sticks','cups','tablespoons','weight']:
    for relative in RELATIVE:
        def relative_case(label=label,relative=relative):
            def test(self):self.scenario(label,relative)
            return test
        setattr(RelativeMatrixTests,f'test_{label}_{relative}',relative_case())


class QuantityControlTests(QuantityFixture):
    def test_authoritative_scoop_is_rendered_without_a_visual_heuristic(self):
        from nutrition_optimizer.meal_optimizer import RecommendedMealItem
        from nutrition_optimizer.recommendation_rendering import render_meal_recommendation,RecommendedPortionRenderer
        from tests.test_recommendation_rendering import recommendation
        food=self.f.fixture.resolved(UNITS['scoops'][0])
        rec=replace(recommendation(RecommendedMealItem(food.occurrence,food.record,Decimal(2))),meal=1)
        rendered=render_meal_recommendation(rec,RecommendedPortionRenderer())
        binding=rendered.meal_plan.items[0].presentation_binding
        self.assertEqual(binding.kind,PresentationKind.AUTHORITATIVE_HOUSEHOLD)
        self.assertIn('1 scoop',rendered.message)
        self.assertEqual(binding.units[0].official_servings_per_unit,Fraction(2))

    def test_nonrecommended_current_food_uses_its_household_authority(self):
        self.save('Scrambled Eggs',descriptive='about 2 baseball-sized portions')
        def output(w):
            c=context(w);name=UNITS['cups'][0];unit=food(c,name)['reportable_units'][0]
            return decision(c,[reference(c,[name],wording=name,q=quantity('presentation_unit','1',unit['unit_id'],'1 cup'))],scope='complete')
        self.runner.payload=output;self.send('1 cup of Tomato Soup. That is all.','additional')
        proposal=self.store.pending(CHAT)[0]
        self.assertFalse(proposal.payload['planned']);self.assertEqual(Decimal(proposal.payload['additional'][0]['official_servings']),Decimal(2))
        self.assertIn('1 cup',proposal.confirmation_text);self.assertNotIn('official servings',proposal.confirmation_text)
        self.assertFalse(self.f.intake());self.send('yes','yes');self.assertEqual(len(self.f.intake()),1)

    def test_invalid_rationals_and_nonfinite_amounts_fail_contract_validation(self):
        from nutrition_optimizer.meal_report_whole_message import SemanticQuantity
        for value in ['0','-1','1/0','NaN','Infinity','1e2','1/'+'1'*81]:
            with self.subTest(value=value),self.assertRaises(ValueError):
                SemanticQuantity(kind='recommendation_relative',value=value,unit=None,text=value)

    def test_source_count_one_two_three_each_divides_by_serving_size(self):
        # Purely distinct recipe definitions: same typed count, different source divisor.
        from nutrition_optimizer.meal_report_world import build_meal_report_world
        from nutrition_optimizer.meal_report_validation import validate_report_claims,BoundSemanticReport
        from nutrition_optimizer.meal_report_whole_message import WholeMessageReportResult
        from tests.test_whole_message_report import claim,report
        active=self.save(UNITS['sticks'][0])
        world=build_meal_report_world(self.f.catalog,self.state,active,chat_guid=CHAT,as_of=self.f.clock.now())
        for label in ['patties','whole_items','sticks']:
            name,divisor,_=UNITS[label];candidate=next(c for c in world.candidates if c.canonical_name==name)
            raw=report(claim(candidate.candidate_id,name,'count',value='2',text='2 items'))
            validated=validate_report_claims(world,BoundSemanticReport(world,WholeMessageReportResult.model_validate(raw)))
            self.assertEqual(validated.accepted[0].official_servings,authoritative_decimal(Fraction(2)/Fraction(Decimal(divisor))))

    def test_quantity_same_guid_concurrent_replay_has_one_fact_and_model_call(self):
        name=UNITS['sticks'][0];self.save(name)
        self.output(name,self.unit_quantity('2'),scope='partial');build=self.runner.payload
        entered=threading.Event();release=threading.Event();errors=[]
        def output(w):
            entered.set()
            if not release.wait(10):raise TimeoutError('release missing')
            return build(w)
        self.runner.payload=output
        def first():
            try:self.send('2 sticks','same-guid')
            except Exception as error:errors.append(error)
        thread=threading.Thread(target=first);thread.start()
        try:
            self.assertTrue(entered.wait(10));self.send('2 sticks','same-guid')
        finally:release.set();thread.join(10)
        self.assertFalse(errors);self.assertFalse(thread.is_alive());self.assertEqual(len(self.runner.calls),1)
        self.assertEqual(len(self.draft().planned_items),1)

    def test_stale_quantity_world_does_not_overwrite_concurrent_revision(self):
        name=UNITS['sticks'][0];active=self.save(name)
        self.output(name,self.unit_quantity('2'))
        # A competing process changes the active plan while semantic inference runs.
        def changed():
            with OfficialNutritionCatalog(self.f.catalog.path) as cat:
                with cat._connection:
                    cat._connection.execute("UPDATE meal_plans SET status='superseded' WHERE plan_id=?",(active.plan_id,))
        self.runner.after=changed
        reply=self.send('2 sticks. That is all.','stale')
        self.assertIn('unchanged',reply);self.assertFalse(self.state.list_active_meal_report_drafts(CHAT))
        self.assertFalse(self.f.intake());self.assertFalse(self.store.pending(CHAT))

    def test_exact_oct17_report_retains_two_blockers_and_one_header(self):
        self.f.save(self.item('French Toast Sticks'),self.item("Potatoes O'Brien",descriptive='about 2 fist-sized portions'),
                    self.item('Scrambled Eggs','1.75',descriptive='about 2 baseball-sized portions'))
        def output(w):
            c=context(w)
            return decision(c,[
                reference(c,['Scrambled Eggs'],wording='eggs',planned='item_3',q=quantity('visual','3','baseball-sized amounts','3 baseball sized amounts')),
                reference(c,['French Toast Sticks'],wording='french toast',planned='item_1',q=quantity('count','2',None,'2 sticks')),
                reference(c,['Pork Sausage Patties','Vegan Sausage Patties'],wording='sauged',q=quantity('count','2',None,'2'))],scope='preserve')
        self.runner.payload=output
        reply=self.send('for breakfast I had 3 baseball sized amounts of eggs, 2 sticks of french toast, and 2 sauged','oct17')
        draft=self.draft();facts={f.plan_item_id:f for f in draft.planned_items}
        self.assertEqual(facts['item_1'].official_servings,authoritative_decimal(Fraction(2,3)))
        self.assertEqual(facts['item_1'].original_quantity_text,'2 sticks')
        self.assertEqual(facts['item_3'].original_quantity_text,'3 baseball sized amounts')
        self.assertEqual(facts['item_3'].unresolved_reason,'descriptive_visual_not_reversible')
        self.assertEqual(len(draft.clarifications),2);self.assertEqual(len(draft.unplanned_items),1)
        self.assertEqual(draft.unplanned_items[0].food_text,'sauged');self.assertEqual(draft.unplanned_items[0].quantity_text,'2')
        self.assertEqual(reply.count('I need a little clarification before I log that:'),1)
        self.assertIn('Pork Sausage Patties',reply);self.assertIn('Vegan Sausage Patties',reply)
        self.assertIn('recommended amount',reply);self.assertNotIn('ounce',reply.lower())
        self.assertNotIn('Anything else',reply);self.assertFalse(self.store.pending(CHAT));self.assertFalse(self.f.intake())

    def test_descriptive_rounding_never_becomes_inverse_authority(self):
        active=self.save('Scrambled Eggs','1.75',descriptive='about 2 baseball-sized portions')
        message=format_meal_message(active.plan)
        self.assertIn('scrambled eggs — about 2 baseball-sized portions',message)
        self.output('Scrambled Eggs',quantity('visual','3','baseball-sized portions','3 baseball-sized portions'))
        reply=self.send('3 baseball-sized portions','first')
        self.assertIn('1½ times',reply);self.assertFalse(self.store.pending(CHAT))
        self.output('Scrambled Eggs',quantity('recommendation_relative','3/2',None,'1.5 times recommended'),existing=True)
        self.send('1.5 times the recommendation','answer')
        self.assertEqual(Decimal(self.store.pending(CHAT)[0].payload['planned'][0]['official_servings']),Decimal('2.625'))
        self.assertFalse(self.f.intake())

    def test_calibrated_visual_uses_only_its_frozen_observation(self):
        food=self.f.fixture.resolved('Observed Grain Bowl')
        calibration=ServingPresentationCalibration('fixture-observed-bowl',1,'Synthetic measured observation: two marked portions per serving',
            food.source_identifier,Decimal(5),'Ounce',food.record.name,Decimal(2),'marked portion','marked portions',('marked portion','marked portions'),scope_content_signature=food.content_signature,scope_station_name=food.occurrence.station_name,scope_station_concept_id=food.occurrence.station_concept_id)
        active=self.save(food.record.name,calibration=calibration)
        self.output(food.record.name,self.unit_quantity('3','calibrated_visual','3 marked portions'))
        self.send('3 marked portions','report');p=self.store.pending(CHAT)[0]
        self.assertEqual(Decimal(p.payload['planned'][0]['official_servings']),Decimal('1.5'))
        loaded=PresentationBinding.from_json(active.plan.items[0].presentation_binding.to_json())
        self.assertEqual(loaded.calibration.provenance,calibration.provenance)

    def test_restart_restatement_and_correction_keep_one_fact(self):
        self.save(UNITS['sticks'][0]);name=UNITS['sticks'][0]
        self.output(name,self.unit_quantity('2'),scope='partial');self.send('2 sticks','first')
        before=self.draft();self.f.catalog.close();self.f.catalog=OfficialNutritionCatalog(self.f.fixture.catalog.path)
        self.addCleanup(self.f.catalog.close);self.state=self.f.state=DurableMealState(self.f.catalog);self.store=MealReportProposalStore(self.state)
        self.output(name,self.unit_quantity('2'),existing=True,scope='preserve');self.send('I had 2 sticks','repeat')
        self.assertEqual(self.draft().draft_id,before.draft_id);self.assertEqual(len(self.draft().planned_items),1)
        self.output(name,self.unit_quantity('9'),existing=True,operation='correction');self.send('Actually 9 sticks. That is all.','correct')
        self.assertEqual(Decimal(self.store.pending(CHAT)[0].payload['planned'][0]['official_servings']),Decimal(3))

    def test_invalid_or_other_food_unit_preserves_saved_fact(self):
        name=UNITS['sticks'][0];self.save(name)
        self.output(name,self.unit_quantity('2'),scope='partial');self.send('2 sticks','first');before=self.draft()
        for label in ['unknown','other_food']:
            def bad(c,item):
                uid='unit_'+'0'*24 if label=='unknown' else food(c,UNITS['cups'][0])['reportable_units'][0]['unit_id']
                return quantity('presentation_unit','2',uid,'2 units')
            self.output(name,bad,existing=True,operation='correction')
            self.assertIn('unchanged',self.send('Actually 2 units',label));self.assertEqual(self.draft(),before)
        self.assertFalse(self.f.intake())

    def test_v1_binding_roundtrips_without_upgrading_descriptive_visual(self):
        active=self.save('Scrambled Eggs','1.75',descriptive='about 2 baseball-sized portions')
        envelope=json.loads(active.plan.items[0].presentation_binding.to_json())
        envelope['payload']['format_version']=1;envelope['payload'].pop('reportable_units');envelope['payload'].pop('exact_official_servings')
        encoded=json.dumps(envelope['payload'],sort_keys=True,separators=(',',':'))
        envelope['sha256']=hashlib.sha256(encoded.encode()).hexdigest()
        original=json.dumps(envelope,sort_keys=True,separators=(',',':'))
        old=PresentationBinding.from_json(original);self.assertEqual(old.to_json(),original)
        self.assertIsNone(old.calibration)
        self.assertFalse(any(u.kind=='calibrated_visual' for u in old.units))
        self.assertIsNone(old.official_servings_for_phrase(active.plan.items[0].food,Decimal('1.75'),'3 baseball-sized portions'))

    def test_recomputed_checksum_cannot_grant_a_forged_unit_ratio(self):
        active=self.save(UNITS['sticks'][0]);envelope=json.loads(active.plan.items[0].presentation_binding.to_json())
        envelope['payload']['reportable_units'][0]['official_servings_per_unit']['numerator']='99'
        encoded=json.dumps(envelope['payload'],sort_keys=True,separators=(',',':'));envelope['sha256']=hashlib.sha256(encoded.encode()).hexdigest()
        with self.assertRaises(ValueError):PresentationBinding.from_json(json.dumps(envelope))


class HandComparisonTests(QuantityFixture):
    def test_half_palm_of_two_palms_is_quarter_not_half_the_plan(self):
        self.save('Braised Vegetables','2',descriptive='About 2 palm-sized pieces; each is thumb-thick.')
        self.output('Braised Vegetables',quantity('visual','0.5','palm','only half my palm'))
        reply=self.send('The veggies only covered half my palm. That was all.', 'report')
        proposal=self.store.pending(CHAT)[0]
        fact=proposal.payload['planned'][0]
        self.assertIn('about a quarter of the suggested portion',reply)
        self.assertEqual(Decimal(fact['official_servings']),Decimal('0.5'))
        self.assertEqual(fact['original_quantity_text'],'only half my palm')
        self.assertEqual(json.loads(fact['quantity_evidence_json'])['authority_kind'],'visual_comparison')
        self.assertFalse(self.f.intake())
        self.send('yes','confirm')
        self.send('yes','confirm')
        self.assertEqual([entry.official_servings for entry in self.f.intake()],[Decimal('0.5')])

    def test_correction_retains_the_estimate_and_original_report_wording(self):
        self.save('Scrambled Eggs',descriptive='About two palm-sized mounds')
        self.output('Scrambled Eggs',quantity('visual','1','palm','a palm'))
        self.send('a palm of eggs','report')
        self.output('Scrambled Eggs',quantity('visual','0.5','palm','half my palm'),existing=True,operation='correction')
        reply=self.send('actually half my palm','revise')
        self.assertIn('about a quarter',reply)
        fact=self.store.pending(CHAT)[0].payload['planned'][0]
        self.assertEqual(json.loads(fact['quantity_evidence_json'])['expression']['text'],'half my palm')
        self.send('yes','approve')
        self.assertTrue(json.loads(self.f.intake()[0].quantity_evidence_json)['approximate_hand_comparison'])

    def test_intake_evidence_follows_food_when_report_order_is_reversed(self):
        self.f.save(self.item('Scrambled Eggs',descriptive='About two fist-sized mounds'),
                    self.item('Braised Vegetables',descriptive='About two palm-sized pieces'))
        def reverse_order(w):
            c=context(w)
            return decision(c, [
                reference(c,['Braised Vegetables'],wording='veggies',planned='item_2',
                          q=quantity('visual','0.5','palm','half my palm')),
                reference(c,['Scrambled Eggs'],wording='eggs',planned='item_1',
                          q=quantity('visual','1','fist','one fist'))],scope='complete')
        self.runner.payload=reverse_order
        self.send('half my palm of veggies and one fist of eggs','report')
        self.send('yes','approve')
        evidence={row.plan_item_id:json.loads(row.quantity_evidence_json) for row in self.f.intake()}
        self.assertEqual(evidence['item_1']['expression']['text'],'one fist')
        self.assertEqual(evidence['item_2']['expression']['text'],'half my palm')
        for key,proof in evidence.items():
            self.assertEqual(key,proof['baseline']['plan_item_id'])

    def test_mismatched_body_reference_stays_in_draft(self):
        self.save('Scrambled Eggs','1.75',descriptive='About two fist-sized mounds')
        self.output('Scrambled Eggs',quantity('visual','0.5','palm','about half a palm'))
        self.send('about half a palm of eggs','report')
        self.assertFalse(self.store.pending(CHAT))
        self.assertEqual(self.draft().planned_items[0].original_quantity_text,'about half a palm')

    def test_vague_followup_cannot_confirm_previous_estimate(self):
        self.save('Scrambled Eggs',descriptive='About two fist-sized mounds')
        self.output('Scrambled Eggs',quantity('visual','1','fist','a fist'))
        self.send('a fist of eggs total','report')
        self.runner.payload=lambda w:decision(context(w),intent='unresolved')
        self.assertIn('Scrambled Eggs',self.send('actually a bit less','correction'))
        self.send('yes','ambiguous-yes')
        self.assertFalse(self.f.intake())

    def test_compare_against_food_only(self):
        from nutrition_optimizer.visual_comparison import anchor
        for descriptor,expected in [
            ('About 1½ closed-fist-sized mounds in total; a fist means a closed fist.',('fist',Fraction(3,2))),
            ('About a fist-and-a-half-sized mound',('fist',Fraction(3,2))),
            ('About a two-fist-sized mound on the plate',('fist',2)),
            ('roughly a palm-sized piece',('palm',1)),
            ('About a stack roughly the size of two closed fists side by side.',('fist',2)),
            ('about one fist-sized ladle',None),
            ('about one ladle with a bowl the size of your fist',None),
            ('about one or two palm-sized pieces',None),
            ('about two handfuls',None),
        ]:
            with self.subTest(descriptor=descriptor):
                self.assertEqual(anchor(self.item('Scrambled Eggs',descriptive=descriptor).presentation_binding),expected)


class AdditionalVisualEstimateTests(QuantityFixture):
    def test_visual_estimate_preserves_other_food_and_requires_approval(self):
        self.save('Scrambled Eggs')
        def report(w):
            c = context(w)
            self.assertTrue(food(c, 'Braised Vegetables')['visual_serving_estimate_allowed'])
            return decision(c, [
                reference(c, ['Whole Rolls'], q=quantity('count', '2', None, 'two')),
                reference(c, ['Braised Vegetables'],
                          q=quantity('visual_serving_estimate', '0.75', 'palm', 'covered half my palm')),
            ], scope='complete')
        self.runner.payload = report
        reply = self.send('Two rolls and the veggies covered half my palm. That was all.', 'report')
        self.assertIn('2 × Whole Rolls', reply)
        self.assertIn('about 3 oz Braised Vegetables (visual estimate)', reply)
        self.assertFalse(self.f.intake())
        self.send('yes', 'approval')
        self.send('yes', 'approval')
        entries = {item.record.name: item for item in self.f.intake()}
        self.assertEqual(set(entries), {'Braised Vegetables', 'Whole Rolls'})
        veg = entries['Braised Vegetables']
        self.assertEqual(veg.official_servings, Decimal('0.75'))
        self.assertEqual(veg.quantity_source, 'explicit_semantic_estimate')
        evidence = json.loads(veg.quantity_evidence_json)
        self.assertEqual(evidence['expression']['text'], 'covered half my palm')

    def test_estimate_can_use_wording_from_the_existing_draft(self):
        self.save('Scrambled Eggs')
        def report(w):
            c = context(w)
            return decision(c, [reference(c, ['Braised Vegetables'], wording='Braised Vegetables',
                q=quantity('visual', '1', 'fist', 'a fist-sized mound'))], scope='complete')
        self.runner.payload = report
        self.send('I ate a fist-sized mound of veggies.', 'report')
        self.assertFalse(self.store.pending(CHAT))
        def estimate(w):
            c = context(w)
            return decision(c, [reference(c, ['Braised Vegetables'], existing=stable(c, 'Braised Vegetables'),
                q=quantity('visual_serving_estimate', '1.25', 'fist', 'a fist-sized mound'))],
                intent='clarification', scope='complete')
        self.runner.payload = estimate
        self.assertIn('about 5 oz Braised Vegetables (visual estimate)', self.send('Can you estimate it?', 'estimate'))
        self.assertFalse(self.f.intake())
        self.send('yes', 'approval')
        self.assertEqual(self.f.intake()[0].official_servings, Decimal('1.25'))

    def test_unspoken_visual_and_count_based_food_stay_unresolved(self):
        self.save('Scrambled Eggs')
        self.runner.payload = lambda w: decision(context(w), [
            reference(context(w), ['Braised Vegetables'],
                      q=quantity('visual_serving_estimate', '1', 'palm', 'a palm')),
            reference(context(w), ['Whole Rolls'],
                      q=quantity('visual_serving_estimate', '1', 'fist', 'a fist of rolls')),
        ], scope='complete')
        reply = self.send('Some vegetables and a fist of rolls.', 'report')
        self.assertIn('clarification', reply)
        self.assertFalse(self.store.pending(CHAT))
        self.assertFalse(self.f.intake())
