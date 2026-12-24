"""Do not report a queued or failed ADS native job as a completed drawing."""
import unittest
from geometry.ads_runtime_client import response_exit_code


class ADSRuntimeClientTests(unittest.TestCase):
    def test_nested_native_failure_is_failure_even_if_outer_request_passes(self):
        self.assertEqual(response_exit_code(dict(result=dict(isError=False,structuredContent=dict(
            run=dict(state='failed'),response=dict(status='passed'))))),1)

    def test_pending_job_requires_receipt_inspection(self):
        for state in ('queued','running','accepted'):
            self.assertEqual(response_exit_code(dict(result=dict(structuredContent=dict(run=dict(state=state))))),2)

    def test_passed_and_protocol_error(self):
        self.assertEqual(response_exit_code(dict(result=dict(structuredContent=dict(run=dict(state='passed'))))),0)
        self.assertEqual(response_exit_code(dict(error=dict(message='Invalid request'))),1)
