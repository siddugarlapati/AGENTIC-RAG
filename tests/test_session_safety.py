import unittest
from unittest.mock import Mock, patch
from src.agentic_rag.session_safety import (
    pdf_identity, synchronize_document, validate_query, build_index, MAX_PDF_BYTES
)

class SessionSafetyTests(unittest.TestCase):
    def test_valid_pdf_fingerprint(self):
        self.assertNotEqual(pdf_identity(b"%PDF-1.7\na"), pdf_identity(b"%PDF-1.7\nb"))

    def test_reject_non_pdf_and_oversize(self):
        for data in [b"", b"hello", b"%PDF-" + b"a" * MAX_PDF_BYTES]:
            with self.assertRaises(ValueError):
                pdf_identity(data)

    def test_change_document_clears_old_index_and_chat(self):
        state = dict(pdf_identity="old", pdf_tool=object(), crew=object(), messages=["old"])
        synchronize_document(state, "new", True)
        self.assertEqual(state, dict(pdf_identity="new", pdf_tool=None, crew=None, messages=[]))

    def test_revoking_consent_clears_old_index(self):
        state = dict(pdf_identity="same", pdf_tool=object(), crew=object(), messages=["old"])
        synchronize_document(state, "same", False)
        self.assertIsNone(state["pdf_tool"])
        self.assertIsNone(state["crew"])
        self.assertEqual(state["messages"], [])

    def test_unchanged_document_keeps_index(self):
        index = object()
        state = dict(pdf_identity="same", pdf_tool=index)
        synchronize_document(state, "same", True)
        self.assertIs(state["pdf_tool"], index)

    def test_denied_or_invalid_never_invokes_indexer(self):
        factory = Mock()
        for data, consent in [(b"%PDF-1.7", False), (b"bad", True)]:
            with self.assertRaises(ValueError):
                build_index(data, consent, factory)
        factory.assert_not_called()

    def test_approved_index_uses_fixed_filename(self):
        factory = Mock()
        with patch("tempfile.TemporaryDirectory") as temp, patch("pathlib.Path.write_bytes") as write:
            temp.return_value.__enter__.return_value = "/synthetic"
            result = build_index(b"%PDF-1.7", True, factory)
        write.assert_called_once_with(b"%PDF-1.7")
        factory.assert_called_once_with(file_path="/synthetic/document.pdf")
        self.assertIs(result, factory.return_value)

    def test_query_bounds(self):
        self.assertEqual(validate_query(" test "), "test")
        for query in [" ", "x" * 2001]:
            with self.assertRaises(ValueError):
                validate_query(query)

if __name__ == "__main__":
    unittest.main()
