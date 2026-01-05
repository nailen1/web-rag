import os
import aiofiles
from typing import Dict, Any, Optional
from pathlib import Path
import PyPDF2
from docx import Document as DocxDocument
import markdown
from models.document import FileType
from utils.logger import get_logger

logger = get_logger(__name__)

class DocumentParser:
    """Document parsing service for various file formats."""
    
    SUPPORTED_EXTENSIONS = {
        '.pdf': FileType.PDF,
        '.txt': FileType.TXT,
        '.docx': FileType.DOCX,
        '.md': FileType.MD,
        '.markdown': FileType.MD
    }
    
    @classmethod
    def get_file_type(cls, filename: str) -> Optional[FileType]:
        """Determine file type from filename extension."""
        extension = Path(filename).suffix.lower()
        return cls.SUPPORTED_EXTENSIONS.get(extension)
    
    @classmethod
    def is_supported_file(cls, filename: str) -> bool:
        """Check if file type is supported."""
        return cls.get_file_type(filename) is not None
    
    async def parse_file(self, file_path: str) -> Dict[str, Any]:
        """Parse a file and extract text content.
        
        Args:
            file_path: Path to the file to parse
            
        Returns:
            Dictionary with parsed content and metadata
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        filename = os.path.basename(file_path)
        file_type = self.get_file_type(filename)
        
        if not file_type:
            raise ValueError(f"Unsupported file type: {filename}")
        
        try:
            if file_type == FileType.PDF:
                content = await self._parse_pdf(file_path)
            elif file_type == FileType.TXT:
                content = await self._parse_txt(file_path)
            elif file_type == FileType.DOCX:
                content = await self._parse_docx(file_path)
            elif file_type == FileType.MD:
                content = await self._parse_markdown(file_path)
            else:
                raise ValueError(f"Parser not implemented for {file_type}")
            
            # Get file stats
            file_stats = os.stat(file_path)
            
            result = {
                'content': content,
                'title': self._extract_title(content, filename),
                'file_type': file_type,
                'file_size': file_stats.st_size,
                'metadata': {
                    'filename': filename,
                    'file_path': file_path,
                    'character_count': len(content),
                    'word_count': len(content.split()) if content else 0
                }
            }
            
            logger.info("File parsed successfully", 
                       filename=filename, 
                       file_type=file_type.value,
                       content_length=len(content))
            
            return result
            
        except Exception as e:
            logger.error("Failed to parse file", 
                        filename=filename, 
                        error=str(e))
            raise
    
    async def _parse_pdf(self, file_path: str) -> str:
        """Parse PDF file and extract text."""
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text_content = []
                
                for page_num, page in enumerate(pdf_reader.pages):
                    try:
                        page_text = page.extract_text()
                        if page_text.strip():
                            text_content.append(f"[Page {page_num + 1}]\n{page_text}")
                    except Exception as e:
                        logger.warning("Failed to extract text from PDF page", 
                                     page_num=page_num, error=str(e))
                        continue
                
                return "\n\n".join(text_content)
                
        except Exception as e:
            logger.error("PDF parsing failed", error=str(e))
            raise ValueError(f"Failed to parse PDF: {str(e)}")
    
    async def _parse_txt(self, file_path: str) -> str:
        """Parse text file."""
        try:
            async with aiofiles.open(file_path, 'r', encoding='utf-8') as file:
                content = await file.read()
                return content
        except UnicodeDecodeError:
            # Try with different encoding
            try:
                async with aiofiles.open(file_path, 'r', encoding='latin-1') as file:
                    content = await file.read()
                    return content
            except Exception as e:
                raise ValueError(f"Failed to decode text file: {str(e)}")
        except Exception as e:
            raise ValueError(f"Failed to parse text file: {str(e)}")
    
    async def _parse_docx(self, file_path: str) -> str:
        """Parse DOCX file and extract text."""
        try:
            doc = DocxDocument(file_path)
            text_content = []
            
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    text_content.append(paragraph.text)
            
            # Extract text from tables
            for table in doc.tables:
                for row in table.rows:
                    row_text = []
                    for cell in row.cells:
                        if cell.text.strip():
                            row_text.append(cell.text.strip())
                    if row_text:
                        text_content.append(" | ".join(row_text))
            
            return "\n\n".join(text_content)
            
        except Exception as e:
            logger.error("DOCX parsing failed", error=str(e))
            raise ValueError(f"Failed to parse DOCX: {str(e)}")
    
    async def _parse_markdown(self, file_path: str) -> str:
        """Parse Markdown file."""
        try:
            async with aiofiles.open(file_path, 'r', encoding='utf-8') as file:
                md_content = await file.read()
            
            # Convert markdown to plain text (remove markdown syntax)
            md = markdown.Markdown()
            html_content = md.convert(md_content)
            
            # Simple HTML tag removal for plain text
            import re
            text_content = re.sub(r'<[^>]+>', '', html_content)
            text_content = re.sub(r'\n\s*\n', '\n\n', text_content)
            
            return text_content.strip()
            
        except Exception as e:
            logger.error("Markdown parsing failed", error=str(e))
            raise ValueError(f"Failed to parse Markdown: {str(e)}")
    
    def _extract_title(self, content: str, filename: str) -> str:
        """Extract title from content or use filename."""
        if not content:
            return Path(filename).stem
        
        # Try to extract title from first line
        lines = content.strip().split('\n')
        if lines:
            first_line = lines[0].strip()
            
            # Remove common markdown/document prefixes
            title_prefixes = ['#', '##', '###', 'Title:', 'TITLE:']
            for prefix in title_prefixes:
                if first_line.startswith(prefix):
                    first_line = first_line[len(prefix):].strip()
            
            # Use first line if it's reasonable length
            if 5 <= len(first_line) <= 100:
                return first_line
        
        # Fallback to filename without extension
        return Path(filename).stem

# Global parser instance
document_parser = DocumentParser()