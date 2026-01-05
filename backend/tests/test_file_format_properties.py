import pytest
import tempfile
import os
from hypothesis import given, strategies as st, settings
from models.document import FileType
from services.document_parser import DocumentParser

# **Feature: rag-web-service, Property 2: File Format Support Universality**
# **Validates: Requirements 1.4**

class TestFileFormatSupport:
    """Property-based tests for universal file format support."""
    
    @pytest.fixture
    def parser(self):
        """Create document parser instance."""
        return DocumentParser()
    
    @given(
        content=st.text(min_size=20, max_size=2000),
        format_type=st.sampled_from(['txt', 'md'])
    )
    @settings(max_examples=30, deadline=45000)
    async def test_text_format_universality(self, parser, content, format_type):
        """
        Property: For any text-based file format (TXT, MD) and any valid content,
        the parser should successfully extract the content without data loss.
        """
        file_extension = f'.{format_type}'
        
        # Create temporary file with content
        with tempfile.NamedTemporaryFile(
            mode='w', 
            suffix=file_extension, 
            delete=False,
            encoding='utf-8'
        ) as f:
            f.write(content)
            temp_path = f.name
        
        try:
            # Verify file type detection
            detected_type = parser.get_file_type(temp_path)
            expected_type = FileType.TXT if format_type == 'txt' else FileType.MD
            assert detected_type == expected_type, f"Should detect {expected_type}"
            
            # Parse the file
            result = await parser.parse_file(temp_path)
            
            # Verify parsing results
            assert result['content'] is not None, "Content should not be None"
            assert len(result['content'].strip()) > 0, "Content should not be empty"
            assert result['file_type'] == expected_type
            assert result['file_size'] > 0, "File size should be positive"
            
            # For simple text formats, content should be preserved
            if format_type == 'txt':
                # Text files should preserve content exactly (minus potential encoding differences)
                assert len(result['content']) >= len(content.strip()) * 0.9, \
                    "Text content should be mostly preserved"
            
        finally:
            # Clean up temporary file
            if os.path.exists(temp_path):
                os.unlink(temp_path)
    
    @given(
        markdown_content=st.text(min_size=50, max_size=1000).map(
            lambda text: f"# Title\n\n{text}\n\n## Section\n\n{text[:100]}"
        )
    )
    @settings(max_examples=20, deadline=30000)
    async def test_markdown_structure_preservation(self, parser, markdown_content):
        """
        Property: For any markdown content with structure (headers, sections),
        the parser should extract meaningful text while handling markdown syntax.
        """
        with tempfile.NamedTemporaryFile(
            mode='w', 
            suffix='.md', 
            delete=False,
            encoding='utf-8'
        ) as f:
            f.write(markdown_content)
            temp_path = f.name
        
        try:
            result = await parser.parse_file(temp_path)
            
            # Verify markdown processing
            assert result['file_type'] == FileType.MD
            assert len(result['content']) > 0, "Should extract content from markdown"
            
            # Content should contain the main text (markdown syntax may be removed)
            content_words = set(result['content'].lower().split())
            original_words = set(markdown_content.lower().split())
            
            # Should preserve most of the meaningful words (excluding markdown syntax)
            meaningful_words = {word for word in original_words 
                              if len(word) > 3 and not word.startswith('#')}
            preserved_words = content_words.intersection(meaningful_words)
            
            if meaningful_words:  # Only check if there are meaningful words
                preservation_ratio = len(preserved_words) / len(meaningful_words)
                assert preservation_ratio > 0.5, \
                    "Should preserve most meaningful content from markdown"
            
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
    
    @given(
        filename=st.text(min_size=1, max_size=50).map(
            lambda name: f"{name.replace('.', '_')}"
        ),
        extension=st.sampled_from(['.txt', '.md', '.pdf', '.docx', '.xyz', '.'])
    )
    @settings(max_examples=50, deadline=15000)
    def test_file_type_detection_consistency(self, parser, filename, extension):
        """
        Property: For any filename with any extension, file type detection
        should be consistent and only return supported types for valid extensions.
        """
        full_filename = f"{filename}{extension}"
        detected_type = parser.get_file_type(full_filename)
        
        # Check consistency with supported extensions
        if extension in parser.SUPPORTED_EXTENSIONS:
            expected_type = parser.SUPPORTED_EXTENSIONS[extension]
            assert detected_type == expected_type, \
                f"Should detect {expected_type} for {extension}"
            assert parser.is_supported_file(full_filename), \
                f"Should recognize {extension} as supported"
        else:
            assert detected_type is None, \
                f"Should not detect type for unsupported extension {extension}"
            assert not parser.is_supported_file(full_filename), \
                f"Should not support extension {extension}"
    
    @given(
        content_variations=st.lists(
            st.text(min_size=10, max_size=500),
            min_size=1, max_size=5
        )
    )
    @settings(max_examples=15, deadline=45000)
    async def test_content_variation_robustness(self, parser, content_variations):
        """
        Property: For any variation of content (different lengths, characters),
        the parser should handle all variations robustly without failing.
        """
        results = []
        
        for i, content in enumerate(content_variations):
            with tempfile.NamedTemporaryFile(
                mode='w', 
                suffix='.txt', 
                delete=False,
                encoding='utf-8'
            ) as f:
                f.write(content)
                temp_path = f.name
            
            try:
                result = await parser.parse_file(temp_path)
                results.append(result)
                
                # Each variation should be parsed successfully
                assert result['content'] is not None
                assert result['file_type'] == FileType.TXT
                assert result['file_size'] >= 0
                
            finally:
                if os.path.exists(temp_path):
                    os.unlink(temp_path)
        
        # All variations should be processed
        assert len(results) == len(content_variations), \
            "All content variations should be processed successfully"
    
    @given(
        empty_or_whitespace=st.one_of(
            st.just(""),
            st.text(max_size=100).filter(lambda x: x.isspace() or len(x.strip()) == 0)
        )
    )
    @settings(max_examples=10, deadline=15000)
    async def test_edge_case_content_handling(self, parser, empty_or_whitespace):
        """
        Property: For edge cases like empty files or whitespace-only content,
        the parser should handle them gracefully without crashing.
        """
        with tempfile.NamedTemporaryFile(
            mode='w', 
            suffix='.txt', 
            delete=False,
            encoding='utf-8'
        ) as f:
            f.write(empty_or_whitespace)
            temp_path = f.name
        
        try:
            result = await parser.parse_file(temp_path)
            
            # Should not crash and should return valid structure
            assert isinstance(result, dict)
            assert 'content' in result
            assert 'file_type' in result
            assert result['file_type'] == FileType.TXT
            
            # Content may be empty for empty files, which is acceptable
            assert result['content'] is not None  # Should not be None
            
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

# Run property tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])