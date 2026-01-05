import os
import shutil
import aiofiles
from typing import List, Dict, Any
from fastapi import UploadFile, HTTPException
from pathlib import Path
import uuid
from config import settings
from models.document import Document, ProcessingStatus
from services.document_parser import document_parser
from utils.logger import get_logger

logger = get_logger(__name__)

class FileUploadService:
    """Service for handling file uploads and storage."""
    
    def __init__(self):
        self.upload_dir = Path(settings.upload_dir)
        self.max_file_size = settings.max_file_size
        self._ensure_upload_directory()
    
    def _ensure_upload_directory(self):
        """Ensure upload directory exists."""
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Upload directory ready", path=str(self.upload_dir))
    
    async def upload_files(self, files: List[UploadFile], metadata: Dict[str, Any] = None) -> List[Document]:
        """Upload and process multiple files.
        
        Args:
            files: List of uploaded files
            metadata: Optional metadata to attach to documents
            
        Returns:
            List of created Document objects
        """
        if not files:
            raise HTTPException(status_code=400, detail="No files provided")
        
        documents = []
        
        for file in files:
            try:
                document = await self.upload_single_file(file, metadata)
                documents.append(document)
            except Exception as e:
                logger.error("Failed to upload file", filename=file.filename, error=str(e))
                # Continue with other files, but log the error
                continue
        
        if not documents:
            raise HTTPException(status_code=400, detail="No files were successfully uploaded")
        
        logger.info("Files uploaded successfully", count=len(documents))
        return documents
    
    async def upload_single_file(self, file: UploadFile, metadata: Dict[str, Any] = None) -> Document:
        """Upload and process a single file.
        
        Args:
            file: Uploaded file
            metadata: Optional metadata
            
        Returns:
            Created Document object
        """
        # Validate file
        await self._validate_file(file)
        
        # Generate unique filename
        file_id = str(uuid.uuid4())
        file_extension = Path(file.filename).suffix
        stored_filename = f"{file_id}{file_extension}"
        file_path = self.upload_dir / stored_filename
        
        try:
            # Save file to disk
            await self._save_file_to_disk(file, file_path)
            
            # Parse file content
            parsed_data = await document_parser.parse_file(str(file_path))
            
            # Create document object
            document = Document(
                title=parsed_data['title'],
                content=parsed_data['content'],
                file_path=str(file_path),
                file_type=parsed_data['file_type'],
                file_size=parsed_data['file_size'],
                processing_status=ProcessingStatus.COMPLETED
            )
            
            logger.info("File uploaded and parsed successfully", 
                       filename=file.filename,
                       document_id=document.id,
                       content_length=len(document.content))
            
            return document
            
        except Exception as e:
            # Clean up file if processing failed
            if file_path.exists():
                file_path.unlink()
            
            logger.error("File upload failed", filename=file.filename, error=str(e))
            raise HTTPException(status_code=500, detail=f"Failed to process file: {str(e)}")
    
    async def _validate_file(self, file: UploadFile):
        """Validate uploaded file."""
        if not file.filename:
            raise HTTPException(status_code=400, detail="No filename provided")
        
        # Check file type
        if not document_parser.is_supported_file(file.filename):
            supported_types = list(document_parser.SUPPORTED_EXTENSIONS.keys())
            raise HTTPException(
                status_code=400, 
                detail=f"Unsupported file type. Supported types: {supported_types}"
            )
        
        # Check file size
        file.file.seek(0, 2)  # Seek to end
        file_size = file.file.tell()
        file.file.seek(0)  # Reset to beginning
        
        if file_size > self.max_file_size:
            raise HTTPException(
                status_code=400,
                detail=f"File too large. Maximum size: {self.max_file_size} bytes"
            )
        
        if file_size == 0:
            raise HTTPException(status_code=400, detail="Empty file")
    
    async def _save_file_to_disk(self, file: UploadFile, file_path: Path):
        """Save uploaded file to disk."""
        try:
            async with aiofiles.open(file_path, 'wb') as f:
                # Read and write in chunks to handle large files
                chunk_size = 8192
                while chunk := await file.read(chunk_size):
                    await f.write(chunk)
            
            logger.debug("File saved to disk", path=str(file_path))
            
        except Exception as e:
            logger.error("Failed to save file to disk", path=str(file_path), error=str(e))
            raise
    
    def delete_file(self, file_path: str) -> bool:
        """Delete a file from storage.
        
        Args:
            file_path: Path to file to delete
            
        Returns:
            True if deleted successfully, False otherwise
        """
        try:
            path = Path(file_path)
            if path.exists() and path.is_file():
                path.unlink()
                logger.info("File deleted successfully", path=file_path)
                return True
            else:
                logger.warning("File not found for deletion", path=file_path)
                return False
        except Exception as e:
            logger.error("Failed to delete file", path=file_path, error=str(e))
            return False
    
    def get_file_info(self, file_path: str) -> Dict[str, Any]:
        """Get information about a stored file."""
        try:
            path = Path(file_path)
            if not path.exists():
                raise FileNotFoundError(f"File not found: {file_path}")
            
            stat = path.stat()
            return {
                'path': str(path),
                'size': stat.st_size,
                'created': stat.st_ctime,
                'modified': stat.st_mtime,
                'exists': True
            }
        except Exception as e:
            logger.error("Failed to get file info", path=file_path, error=str(e))
            return {'exists': False, 'error': str(e)}

# Global upload service instance
file_upload_service = FileUploadService()