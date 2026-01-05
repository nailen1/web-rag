import pytest
import asyncio
from hypothesis import given, strategies as st, settings
from typing import List, Dict, Any
import numpy as np
from database.qdrant_client import QdrantVectorStore

# **Feature: rag-web-service, Property 11: Data Persistence Across Restarts**
# **Validates: Requirements 5.5**

class TestVectorStorePersistence:
    """Property-based tests for vector store data persistence."""
    
    @pytest.fixture
    async def vector_store(self):
        """Create a test vector store instance."""
        store = QdrantVectorStore()
        store.collection_name = "test_documents"  # Use test collection
        await store.connect()
        yield store
        
        # Cleanup: delete test collection
        try:
            store.client.delete_collection("test_documents")
        except:
            pass
    
    @given(
        documents=st.lists(
            st.fixed_dictionaries({
                'content': st.text(min_size=10, max_size=1000),
                'embedding': st.lists(st.floats(min_value=-1.0, max_value=1.0), 
                                    min_size=1536, max_size=1536),
                'metadata': st.dictionaries(
                    st.text(min_size=1, max_size=50),
                    st.one_of(st.text(max_size=100), st.integers(), st.booleans()),
                    min_size=0, max_size=5
                )
            }),
            min_size=1, max_size=10
        )
    )
    @settings(max_examples=100, deadline=30000)
    async def test_data_persistence_across_restarts(self, vector_store, documents):
        """
        Property: For any set of documents stored in the vector database,
        the data should remain accessible after reconnection.
        
        This tests the persistence requirement that data survives system restarts.
        """
        # Add documents to vector store
        doc_ids = await vector_store.add_documents(documents)
        
        # Verify documents were added
        assert len(doc_ids) == len(documents)
        
        # Simulate restart by creating new connection
        new_store = QdrantVectorStore()
        new_store.collection_name = vector_store.collection_name
        await new_store.connect()
        
        # Search for each document using its embedding
        for i, doc in enumerate(documents):
            results = await new_store.search_similar(
                query_vector=doc['embedding'],
                limit=1,
                score_threshold=0.99  # Very high threshold for exact match
            )
            
            # The document should be found with high similarity
            assert len(results) > 0, f"Document {i} not found after restart"
            assert results[0]['content'] == doc['content']
            assert results[0]['metadata'] == doc['metadata']
    
    @given(
        batch_size=st.integers(min_value=1, max_value=50)
    )
    @settings(max_examples=20, deadline=15000)
    async def test_collection_info_persistence(self, vector_store, batch_size):
        """
        Property: For any number of documents added to the collection,
        the collection info should accurately reflect the count after restart.
        """
        # Generate test documents
        documents = []
        for i in range(batch_size):
            documents.append({
                'content': f"Test document {i}",
                'embedding': np.random.rand(1536).tolist(),
                'metadata': {'index': i, 'batch': 'test'}
            })
        
        # Add documents
        await vector_store.add_documents(documents)
        
        # Get initial collection info
        info_before = await vector_store.get_collection_info()
        
        # Create new connection (simulate restart)
        new_store = QdrantVectorStore()
        new_store.collection_name = vector_store.collection_name
        await new_store.connect()
        
        # Get collection info after restart
        info_after = await new_store.get_collection_info()
        
        # Points count should be preserved
        assert info_after['points_count'] >= batch_size
        assert info_after['vectors_count'] >= batch_size

# Run property tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])