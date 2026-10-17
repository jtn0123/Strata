"""Experimental Responses request translation; no HTTP, model or tool execution."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from api_requests import RequestError
from responses_contract import prepare_chat_request


class ResponsesContractTests(unittest.TestCase):
    def translate(self, body): return prepare_chat_request(body, experimental=True)

    def test_disabled_by_default_and_no_live_endpoint_registration(self):
        with self.assertRaisesRegex(RequestError, 'experimental'):
            prepare_chat_request({'input': 'hello'})
        import api_requests
        self.assertNotIn('/v1/responses', api_requests.CHECKS)

    def test_text_instructions_sampling_and_input_are_not_mutated(self):
        body=dict(input='hello', instructions='Be brief.', model='local', max_output_tokens=123,
                  temperature=.5, top_p=.8, stream=False, store=False)
        original=copy.deepcopy(body)
        result=self.translate(body)
        self.assertEqual(result, dict(model='local', messages=[dict(role='system',content='Be brief.'),
            dict(role='user',content='hello')], max_tokens=123, temperature=.5, top_p=.8, stream=False))
        self.assertEqual(body, original)

    def test_ordered_messages_and_tool_round_trip_preserve_call_id(self):
        body={'input': [dict(role='developer', content=[dict(type='input_text',text='Use tools.')]),
              dict(type='function_call', call_id='call_1', name='lookup', arguments='{"q":"x"}'),
              dict(type='function_call_output', call_id='call_1', output='{"found":true}'),
              dict(role='user', content='Explain')],
              'tools':[dict(type='function',name='lookup',description='Find x',parameters={'type':'object'})]}
        result=self.translate(body)
        self.assertEqual([m['role'] for m in result['messages']], ['developer','assistant','tool','user'])
        self.assertEqual(result['messages'][1]['tool_calls'][0]['id'], 'call_1')
        self.assertEqual(result['messages'][2], dict(role='tool',tool_call_id='call_1',content='{"found":true}'))
        self.assertEqual(result['tools'][0]['function']['name'], 'lookup')

    def test_assistant_output_text_is_preserved(self):
        result=self.translate({'input':[dict(type='message',role='assistant',
            content=[dict(type='output_text',text='Earlier answer')]),dict(role='user',content='Again')]})
        self.assertEqual(result['messages'][0],dict(role='assistant',content='Earlier answer'))

    def test_unsupported_features_fail_instead_of_being_silently_dropped(self):
        for change in [dict(store=True),dict(previous_response_id='resp_1'),dict(background=True),
                       dict(text={'format':{'type':'json_schema'}}),dict(tool_choice='required'),
                       dict(parallel_tool_calls=False)]:
            with self.subTest(change=change), self.assertRaises(RequestError):
                self.translate(dict(input='hello',**change))

    def test_invalid_input_shapes_and_values_are_rejected(self):
        for body in [None,[],{},dict(input=[]),dict(input=123),dict(input='x',instructions=2),
                     dict(input='x',max_output_tokens=True),dict(input='x',max_output_tokens=0),
                     dict(input='x',temperature=float('inf')),dict(input=[None]),
                     dict(input=[dict(role='user',content=[dict(type='input_image',image_url='x')])]),
                     dict(input=[dict(type='reasoning',summary=[])])]:
            with self.subTest(body=body),self.assertRaises(RequestError): self.translate(body)

    def test_tool_output_needs_a_matching_call_and_cannot_be_reused(self):
        call=dict(type='function_call',call_id='call_1',name='lookup',arguments='{}')
        output=dict(type='function_call_output',call_id='call_1',output='ok')
        for sequence in [[output],[call,call],[call,output,output],
                         [dict(call,arguments='not JSON')], [dict(call,call_id='')],
                         [call,dict(output,output=[dict(type='input_image')])]]:
            with self.subTest(sequence=sequence),self.assertRaises(RequestError): self.translate({'input':sequence})

    def test_minimal_function_defaults_and_argument_object_validation(self):
        result=self.translate(dict(input='x',tools=[dict(type='function',name='lookup')]))
        self.assertEqual(result['tools'],[dict(type='function',function=dict(name='lookup',parameters={}))])
        for arguments in ('null','[]','123','{"x":NaN}'):
            with self.subTest(arguments=arguments),self.assertRaises(RequestError):
                self.translate(dict(input=[dict(type='function_call',call_id='one',name='lookup',arguments=arguments)]))
        with self.assertRaises(RequestError):
            self.translate(dict(input='x',tools=[dict(type='function',name='lookup')]*2))

    def test_function_definitions_are_explicit_and_bounded_to_supported_shape(self):
        for tool in [None,dict(type='web_search'),dict(type='function',name=''),
                     dict(type='function',name='x',parameters=[]),dict(type='function',name='x',strict=True),
                     dict(type='function',name='x',description=1)]:
            with self.subTest(tool=tool),self.assertRaises(RequestError): self.translate(dict(input='x',tools=[tool]))


if __name__ == '__main__': unittest.main()
