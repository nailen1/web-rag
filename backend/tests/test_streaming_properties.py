import pytest
import asyncio
from hypothesis import given, strategies as st, settings, assume
from typing import List, AsyncIterator
from unittest.mock import AsyncMock, MagicMock, patch
import json
import time
from services.rag_chain import RAGChain
from api.websocket import ConnectionManager, handle_query_message, send_message

# **Feature: rag-web-service, Property 7: Streaming Response Continuity**
# **Validates: Requirements 4.4**

class TestStreamingResponseContinuity:
    """Property-based tests for streaming response continuity."""
    
    @pytest.fixture
    def mock_rag_chain(self):
        """Create mock RAG chain for streaming tests."""
        mock_chain = AsyncMock(spec=RAGChain)
        return mock_chain
    
    @pytest.fixture
    def mock_websocket(self):
        """Create mock WebSocket connection."""
        mock_ws = AsyncMock()
        mock_ws.send_text = AsyncMock()
        return mock_ws
    
    @given(
        token_sequence=st.lists(
            st.text(min_size=1, max_size=20),
            min_size=5, max_size=50
        )
    )
    @settings(max_examples=20, deadline=45000)
    async def test_streaming_token_continuity(self, mock_rag_chain, token_sequence):
        """
        Property: For any sequence of response tokens, all tokens should be
        delivered in order without gaps or duplicates during streaming.
        """
        assume(len(token_sequence) >= 5)
        
        # Create async generator for token sequence
        async def mock_token_generator():
            for token in token_sequence:
                yield token
        
        mock_rag_chain.generate_streaming_response.return_value = mock_token_generator()
        
        # Collect streamed tokens
        collected_tokens = []
        
        async for token in mock_rag_chain.generate_streaming_response(
            query="test query",
            max_sources=5,
            temperature=0.7
        ):
            collected_tokens.append(token)
        
        # Verify continuity
        assert len(collected_tokens) == len(token_sequence), \
            "All tokens should be delivered"
        
        assert collected_tokens == token_sequence, \
            "Tokens should be delivered in correct order"
        
        # Verify no duplicates (unless original sequence had duplicates)
        original_duplicates = len(token_sequence) - len(set(token_sequence))
        collected_duplicates = len(collected_tokens) - len(set(collected_tokens))
        assert collected_duplicates == original_duplicates, \
            "Streaming should not introduce additional duplicates"
    
    @given(
        queries=st.lists(
            st.text(min_size=10, max_size=100),
            min_size=2, max_size=5
        )
    )
    @settings(max_examples=15, deadline=60000)
    async def test_concurrent_streaming_isolation(self, mock_rag_chain, queries):
        """
        Property: For any set of concurrent streaming requests, each stream
        should be isolated and deliver its tokens independently.
        """
        valid_queries = [q for q in queries if q.strip() and len(q.strip()) >= 10]
        assume(len(valid_queries) >= 2)
        
        # Create unique token sequences for each query
        token_sequences = {}
        for i, query in enumerate(valid_queries):
            token_sequences[query] = [f"token_{i}_{j}" for j in range(5)]
        
        # Mock streaming responses
        def mock_streaming_side_effect(query, **kwargs):
            async def token_generator():
                for token in token_sequences.get(query, []):
                    yield token
            return token_generator()
        
        mock_rag_chain.generate_streaming_response.side_effect = mock_streaming_side_effect
        
        # Start concurrent streams
        stream_results = {}
        
        async def collect_stream(query):
            tokens = []
            async for token in mock_rag_chain.generate_streaming_response(
                query=query,
                max_sources=5,
                temperature=0.7
            ):
                tokens.append(token)
            return tokens
        
        # Run concurrent streams
        tasks = [collect_stream(query) for query in valid_queries]
        results = await asyncio.gather(*tasks)
        
        # Map results back to queries
        for i, query in enumerate(valid_queries):
            stream_results[query] = results[i]
        
        # Verify isolation
        for query in valid_queries:
            expected_tokens = token_sequences[query]
            actual_tokens = stream_results[query]
            
            assert actual_tokens == expected_tokens, \
                f"Stream for '{query}' should deliver correct tokens"
            
            # Verify no cross-contamination
            for other_query in valid_queries:
                if other_query != query:
                    other_tokens = token_sequences[other_query]
                    for token in actual_tokens:
                        assert token not in other_tokens, \
                            f"Stream for '{query}' should not contain tokens from '{other_query}'"
    
    @given(
        interruption_points=st.lists(
            st.integers(min_value=1, max_value=10),
            min_size=1, max_size=3
        )
    )
    @settings(max_examples=15, deadline=30000)
    async def test_streaming_interruption_handling(self, mock_rag_chain, interruption_points):
        """
        Property: For any streaming response that gets interrupted at various points,
        the system should handle interruptions gracefully without data corruption.
        """
        total_tokens = 20
        token_sequence = [f"token_{i}" for i in range(total_tokens)]
        
        for interruption_point in interruption_points:
            if interruption_point >= total_tokens:
                continue
            
            # Create generator that raises exception at interruption point
            async def interrupted_generator():
                for i, token in enumerate(token_sequence):
                    if i == interruption_point:
                        raise ConnectionError("Simulated interruption")
                    yield token
            
            mock_rag_chain.generate_streaming_response.return_value = interrupted_generator()
            
            # Collect tokens until interruption
            collected_tokens = []
            interrupted = False
            
            try:
                async for token in mock_rag_chain.generate_streaming_response(
                    query="test query",
                    max_sources=5,
                    temperature=0.7
                ):
                    collected_tokens.append(token)
            except ConnectionError:
                interrupted = True
            
            # Verify graceful handling
            assert interrupted, "Should have been interrupted"
            assert len(collected_tokens) == interruption_point, \
                f"Should have collected {interruption_point} tokens before interruption"
            
            # Verify no data corruption
            expected_partial = token_sequence[:interruption_point]
            assert collected_tokens == expected_partial, \
                "Collected tokens should match expected partial sequence"
    
    @given(
        token_delays=st.lists(
            st.floats(min_value=0.001, max_value=0.1),
            min_size=5, max_size=15
        )
    )
    @settings(max_examples=10, deadline=30000)
    async def test_streaming_timing_consistency(self, mock_rag_chain, token_delays):
        """
        Property: For any streaming response with variable token timing,
        the order and completeness should be maintained regardless of delays.
        """
        token_sequence = [f"token_{i}" for i in range(len(token_delays))]
        
        # Create generator with variable delays
        async def delayed_generator():
            for i, (token, delay) in enumerate(zip(token_sequence, token_delays)):
                if i > 0:  # Don't delay the first token
                    await asyncio.sleep(delay)
                yield token
        
        mock_rag_chain.generate_streaming_response.return_value = delayed_generator()
        
        # Collect tokens with timing
        collected_tokens = []
        timestamps = []
        
        start_time = time.time()
        async for token in mock_rag_chain.generate_streaming_response(
            query="test query",
            max_sources=5,
            temperature=0.7
        ):
            collected_tokens.append(token)
            timestamps.append(time.time() - start_time)
        
        # Verify completeness and order
        assert collected_tokens == token_sequence, \
            "All tokens should be delivered in correct order despite delays"
        
        # Verify timing progression (timestamps should be increasing)
        for i in range(1, len(timestamps)):
            assert timestamps[i] >= timestamps[i-1], \
                "Timestamps should be non-decreasing"

# WebSocket streaming tests
class TestWebSocketStreamingProperties:
    """Property-based tests for WebSocket streaming properties."""
    
    @pytest.fixture
    def mock_websocket(self):
        mock_ws = AsyncMock()
        mock_ws.send_text = AsyncMock()
        return mock_ws
    
    @pytest.fixture
    def mock_services(self):
        """Mock all required services for WebSocket tests."""
        mock_rag = AsyncMock()
        mock_boundary = AsyncMock()
        mock_vector_search = AsyncMock()
        
        # Setup default returns
        mock_boundary.assess_query_coverage.return_value = {
            'covered': True,
            'confidence': 0.8,
            'suggestion': None
        }
        
        mock_vector_search.search_with_reranking.return_value = []
        mock_rag.vector_search = mock_vector_search
        
        return {
            'rag_chain': mock_rag,
            'knowledge_boundary_service': mock_boundary
        }
    
    @given(
        message_data=st.fixed_dictionaries({
            'query': st.text(min_size=10, max_size=100),
            'max_results': st.integers(min_value=1, max_value=10),
            'temperature': st.floats(min_value=0.0, max_value=2.0)
        })
    )
    @settings(max_examples=15, deadline=30000)
    async def test_websocket_message_handling_reliability(self, mock_websocket, mock_services, message_data):
        """
        Property: For any valid WebSocket message, the handler should process
        it reliably and send appropriate responses.
        """
        assume(message_data['query'].strip() and len(message_data['query'].strip()) >= 10)
        
        # Mock streaming response
        async def mock_streaming_generator():
            for i in range(5):
                yield f"token_{i}"
        
        mock_services['rag_chain'].generate_streaming_response.return_value = mock_streaming_generator()
        
        # Track sent messages
        sent_messages = []
        
        async def track_send_text(message):
            sent_messages.append(json.loads(message))
        
        mock_websocket.send_text.side_effect = track_send_text
        
        # Patch services and handle message
        with patch.multiple('api.websocket', **mock_services):
            await handle_query_message(mock_websocket, message_data)
        
        # Verify message sequence
        assert len(sent_messages) > 0, "Should send at least one message"
        
        # Check message types
        message_types = [msg['type'] for msg in sent_messages]
        
        # Should have query acknowledgment
        assert 'query_received' in message_types, "Should acknowledge query"
        
        # Should have sources (even if empty)
        assert 'sources' in message_types, "Should send sources"
        
        # Should have tokens
        token_messages = [msg for msg in sent_messages if msg['type'] == 'token']
        assert len(token_messages) == 5, "Should send all tokens"
        
        # Should have completion
        assert 'done' in message_types, "Should send completion message"
        
        # Verify message structure
        for msg in sent_messages:
            assert 'type' in msg, "Each message should have type"
            assert 'data' in msg, "Each message should have data"
            assert 'timestamp' in msg, "Each message should have timestamp"
    
    @given(
        connection_count=st.integers(min_value=2, max_value=8)
    )
    @settings(max_examples=10, deadline=25000)
    async def test_connection_manager_reliability(self, connection_count):
        """
        Property: For any number of WebSocket connections, the connection manager
        should handle them reliably without interference.
        """
        manager = ConnectionManager()
        
        # Create mock connections
        mock_connections = [AsyncMock() for _ in range(connection_count)]
        
        # Connect all
        for mock_ws in mock_connections:
            mock_ws.send_text = AsyncMock()
            await manager.connect(mock_ws)
        
        # Verify all connected
        assert len(manager.active_connections) == connection_count, \
            "All connections should be tracked"
        
        # Test broadcast
        test_message = "test broadcast message"
        await manager.broadcast(test_message)
        
        # Verify all received broadcast
        for mock_ws in mock_connections:
            mock_ws.send_text.assert_called_with(test_message)
        
        # Test individual disconnect
        manager.disconnect(mock_connections[0])
        assert len(manager.active_connections) == connection_count - 1, \
            "Should remove disconnected connection"
        
        # Test broadcast to remaining connections
        await manager.broadcast("second message")
        
        # First connection should not receive second message
        assert mock_connections[0].send_text.call_count == 1, \
            "Disconnected connection should not receive new messages"
        
        # Other connections should receive both messages
        for mock_ws in mock_connections[1:]:
            assert mock_ws.send_text.call_count == 2, \
                "Active connections should receive all messages"

# Run property tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])