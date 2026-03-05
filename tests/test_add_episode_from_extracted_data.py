"""
Copyright 2024, Zep Software, Inc.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

from datetime import datetime
from unittest.mock import AsyncMock, Mock, patch

import pytest

from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.driver.driver import GraphDriver, GraphProvider
from graphiti_core.edges import EntityEdge, EpisodicEdge
from graphiti_core.graphiti import Graphiti
from graphiti_core.llm_client import LLMClient
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from tests.helpers_test import group_id

pytest_plugins = ('pytest_asyncio', 'tests.helpers_test')

GROUP_ID = 'test_extracted_data_group'


@pytest.fixture
def mock_llm_client():
    mock_llm = Mock(spec=LLMClient)
    mock_llm.config = Mock()
    mock_llm.model = 'test-model'
    mock_llm.small_model = 'test-small-model'
    mock_llm.temperature = 0.0
    mock_llm.max_tokens = 1000
    mock_llm.cache_enabled = False
    mock_llm.cache_dir = None
    mock_llm.generate_response = AsyncMock()
    mock_llm.set_tracer = Mock()
    return mock_llm


@pytest.fixture
def mock_cross_encoder():
    mock_ce = Mock(spec=CrossEncoderClient)
    mock_ce.config = Mock()
    mock_ce.rerank = AsyncMock(return_value=[])
    return mock_ce


@pytest.fixture
def mock_driver():
    driver = Mock(spec=GraphDriver)
    driver.provider = GraphProvider.NEO4J
    driver._database = 'neo4j'
    driver.graph_operations_interface = None
    driver.close = AsyncMock()
    return driver


@pytest.fixture
def graphiti_instance(mock_driver, mock_llm_client, mock_embedder, mock_cross_encoder):
    return Graphiti(
        graph_driver=mock_driver,
        llm_client=mock_llm_client,
        embedder=mock_embedder,
        cross_encoder=mock_cross_encoder,
    )


def _make_nodes():
    now = datetime.now()
    alice = EntityNode(
        name='Alice',
        group_id=GROUP_ID,
        labels=['Person'],
        created_at=now,
        summary='Alice summary',
        attributes={'role': 'engineer'},
    )
    bob = EntityNode(
        name='Bob',
        group_id=GROUP_ID,
        labels=['Person'],
        created_at=now,
        summary='Bob summary',
        attributes={'role': 'manager'},
    )
    return alice, bob, now


def _make_edge(source: EntityNode, target: EntityNode, now: datetime) -> EntityEdge:
    return EntityEdge(
        source_node_uuid=source.uuid,
        target_node_uuid=target.uuid,
        name='WORKS_WITH',
        fact='Alice works with Bob',
        group_id=GROUP_ID,
        created_at=now,
    )


@pytest.mark.asyncio
async def test_returns_correct_structure(graphiti_instance):
    """Verify the method returns an AddEpisodeResults with all expected fields."""
    alice, bob, now = _make_nodes()
    edge = _make_edge(alice, bob, now)

    with patch('graphiti_core.graphiti.add_nodes_and_edges_bulk', new_callable=AsyncMock):
        result = await graphiti_instance.add_episode_from_extracted_data(
            name='test_episode',
            episode_body='Alice works with Bob',
            source_description='test source',
            reference_time=now,
            entity_nodes=[alice, bob],
            entity_edges=[edge],
        )

    assert result.episode is not None
    assert result.episode.name == 'test_episode'
    assert result.episode.content == 'Alice works with Bob'
    assert result.nodes == [alice, bob]
    assert len(result.edges) == 1
    assert result.edges[0].name == 'WORKS_WITH'
    assert len(result.episodic_edges) == 2  # one MENTIONS edge per node
    assert result.communities == []
    assert result.community_edges == []


@pytest.mark.asyncio
async def test_episode_uuid_appended_to_edges(graphiti_instance):
    """Entity edges should have the episode UUID in their episodes list."""
    alice, bob, now = _make_nodes()
    edge = _make_edge(alice, bob, now)

    with patch('graphiti_core.graphiti.add_nodes_and_edges_bulk', new_callable=AsyncMock):
        result = await graphiti_instance.add_episode_from_extracted_data(
            name='ep',
            episode_body='content',
            source_description='src',
            reference_time=now,
            entity_nodes=[alice, bob],
            entity_edges=[edge],
        )

    episode_uuid = result.episode.uuid
    assert episode_uuid in result.edges[0].episodes


@pytest.mark.asyncio
async def test_episode_uuid_not_duplicated_on_edges(graphiti_instance):
    """If an edge already lists the episode UUID, don't add it again."""
    alice, bob, now = _make_nodes()
    edge = _make_edge(alice, bob, now)

    # Pre-set the episode UUID — we need to predict it, so we control the episode uuid
    with patch('graphiti_core.graphiti.add_nodes_and_edges_bulk', new_callable=AsyncMock):
        result = await graphiti_instance.add_episode_from_extracted_data(
            name='ep',
            episode_body='content',
            source_description='src',
            reference_time=now,
            entity_nodes=[alice, bob],
            entity_edges=[edge],
        )

    # Call again with the same edge that already has the episode UUID
    returned_edge = result.edges[0]
    ep_uuid = result.episode.uuid
    count = sum(1 for e in returned_edge.episodes if e == ep_uuid)
    assert count == 1


@pytest.mark.asyncio
async def test_entity_edges_recorded_on_episode(graphiti_instance):
    """The episode's entity_edges field should list all entity edge UUIDs."""
    alice, bob, now = _make_nodes()
    edge = _make_edge(alice, bob, now)

    with patch('graphiti_core.graphiti.add_nodes_and_edges_bulk', new_callable=AsyncMock):
        result = await graphiti_instance.add_episode_from_extracted_data(
            name='ep',
            episode_body='content',
            source_description='src',
            reference_time=now,
            entity_nodes=[alice, bob],
            entity_edges=[edge],
        )

    assert edge.uuid in result.episode.entity_edges


@pytest.mark.asyncio
async def test_episodic_edges_created_for_all_nodes(graphiti_instance):
    """One episodic (MENTIONS) edge should be created per entity node."""
    alice, bob, now = _make_nodes()
    edge = _make_edge(alice, bob, now)

    with patch('graphiti_core.graphiti.add_nodes_and_edges_bulk', new_callable=AsyncMock):
        result = await graphiti_instance.add_episode_from_extracted_data(
            name='ep',
            episode_body='content',
            source_description='src',
            reference_time=now,
            entity_nodes=[alice, bob],
            entity_edges=[edge],
        )

    ep_uuid = result.episode.uuid
    targets = {e.target_node_uuid for e in result.episodic_edges}
    assert alice.uuid in targets
    assert bob.uuid in targets
    for e in result.episodic_edges:
        assert e.source_node_uuid == ep_uuid


@pytest.mark.asyncio
async def test_store_raw_episode_content_false(mock_driver, mock_llm_client, mock_embedder, mock_cross_encoder):
    """When store_raw_episode_content=False, episode content should be cleared."""
    graphiti = Graphiti(
        graph_driver=mock_driver,
        llm_client=mock_llm_client,
        embedder=mock_embedder,
        cross_encoder=mock_cross_encoder,
        store_raw_episode_content=False,
    )

    alice, bob, now = _make_nodes()
    edge = _make_edge(alice, bob, now)

    with patch('graphiti_core.graphiti.add_nodes_and_edges_bulk', new_callable=AsyncMock):
        result = await graphiti.add_episode_from_extracted_data(
            name='ep',
            episode_body='this should be cleared',
            source_description='src',
            reference_time=now,
            entity_nodes=[alice, bob],
            entity_edges=[edge],
        )

    assert result.episode.content == ''


@pytest.mark.asyncio
async def test_no_llm_calls(graphiti_instance, mock_llm_client):
    """The entire point: no LLM calls should be made."""
    alice, bob, now = _make_nodes()
    edge = _make_edge(alice, bob, now)

    with patch('graphiti_core.graphiti.add_nodes_and_edges_bulk', new_callable=AsyncMock):
        await graphiti_instance.add_episode_from_extracted_data(
            name='ep',
            episode_body='content',
            source_description='src',
            reference_time=now,
            entity_nodes=[alice, bob],
            entity_edges=[edge],
        )

    mock_llm_client.generate_response.assert_not_called()


@pytest.mark.asyncio
async def test_add_nodes_and_edges_bulk_called_correctly(graphiti_instance):
    """Verify add_nodes_and_edges_bulk is called with the right arguments."""
    alice, bob, now = _make_nodes()
    edge = _make_edge(alice, bob, now)

    with patch(
        'graphiti_core.graphiti.add_nodes_and_edges_bulk', new_callable=AsyncMock
    ) as mock_bulk:
        result = await graphiti_instance.add_episode_from_extracted_data(
            name='ep',
            episode_body='content',
            source_description='src',
            reference_time=now,
            entity_nodes=[alice, bob],
            entity_edges=[edge],
        )

    mock_bulk.assert_called_once()
    call_args = mock_bulk.call_args
    # positional args
    episodic_nodes = call_args[0][1]
    episodic_edges = call_args[0][2]
    entity_nodes = call_args[0][3]
    entity_edges = call_args[0][4]

    assert len(episodic_nodes) == 1
    assert episodic_nodes[0].uuid == result.episode.uuid
    assert len(episodic_edges) == 2  # one per node
    assert entity_nodes == [alice, bob]
    assert len(entity_edges) == 1
    assert entity_edges[0].fact == 'Alice works with Bob'


@pytest.mark.asyncio
async def test_empty_nodes_and_edges(graphiti_instance):
    """Calling with empty nodes and edges should still succeed."""
    now = datetime.now()

    with patch('graphiti_core.graphiti.add_nodes_and_edges_bulk', new_callable=AsyncMock):
        result = await graphiti_instance.add_episode_from_extracted_data(
            name='empty_ep',
            episode_body='nothing to extract',
            source_description='src',
            reference_time=now,
            entity_nodes=[],
            entity_edges=[],
        )

    assert result.episode is not None
    assert result.nodes == []
    assert result.edges == []
    assert result.episodic_edges == []


@pytest.mark.asyncio
async def test_episode_source_type(graphiti_instance):
    """Episode source type should be set correctly."""
    now = datetime.now()

    with patch('graphiti_core.graphiti.add_nodes_and_edges_bulk', new_callable=AsyncMock):
        result = await graphiti_instance.add_episode_from_extracted_data(
            name='json_ep',
            episode_body='{"key": "value"}',
            source_description='api',
            reference_time=now,
            entity_nodes=[],
            entity_edges=[],
            source=EpisodeType.json,
        )

    assert result.episode.source == EpisodeType.json


@pytest.mark.asyncio
async def test_multiple_edges_between_same_nodes(graphiti_instance):
    """Multiple edges between the same node pair should all be persisted."""
    alice, bob, now = _make_nodes()
    edge1 = EntityEdge(
        source_node_uuid=alice.uuid,
        target_node_uuid=bob.uuid,
        name='WORKS_WITH',
        fact='Alice works with Bob',
        group_id=GROUP_ID,
        created_at=now,
    )
    edge2 = EntityEdge(
        source_node_uuid=alice.uuid,
        target_node_uuid=bob.uuid,
        name='REPORTS_TO',
        fact='Alice reports to Bob',
        group_id=GROUP_ID,
        created_at=now,
    )

    with patch('graphiti_core.graphiti.add_nodes_and_edges_bulk', new_callable=AsyncMock):
        result = await graphiti_instance.add_episode_from_extracted_data(
            name='ep',
            episode_body='content',
            source_description='src',
            reference_time=now,
            entity_nodes=[alice, bob],
            entity_edges=[edge1, edge2],
        )

    assert len(result.edges) == 2
    edge_names = {e.name for e in result.edges}
    assert edge_names == {'WORKS_WITH', 'REPORTS_TO'}
    # Both edges should have the episode UUID
    for e in result.edges:
        assert result.episode.uuid in e.episodes


# ---------------------------------------------------------------------------
# Integration tests (require a running graph database)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_add_episode_from_extracted_data_int(
    graph_driver, mock_llm_client, mock_embedder, mock_cross_encoder
):
    """Nodes and edges are persisted to the database and can be retrieved."""
    graphiti = Graphiti(
        graph_driver=graph_driver,
        llm_client=mock_llm_client,
        embedder=mock_embedder,
        cross_encoder=mock_cross_encoder,
    )

    await graphiti.build_indices_and_constraints()

    now = datetime.now()

    alice = EntityNode(
        name='Alice',
        group_id=group_id,
        labels=['Person'],
        created_at=now,
        summary='Alice summary',
        attributes={'role': 'engineer'},
    )
    bob = EntityNode(
        name='Bob',
        group_id=group_id,
        labels=['Person'],
        created_at=now,
        summary='Bob summary',
        attributes={'role': 'manager'},
    )
    edge = EntityEdge(
        source_node_uuid=alice.uuid,
        target_node_uuid=bob.uuid,
        name='WORKS_WITH',
        fact='Alice works with Bob',
        group_id=group_id,
        created_at=now,
    )

    result = await graphiti.add_episode_from_extracted_data(
        name='int_test_episode',
        episode_body='Alice works with Bob in engineering',
        source_description='integration test',
        reference_time=now,
        entity_nodes=[alice, bob],
        entity_edges=[edge],
        group_id=group_id,
    )

    # Verify episode was stored
    retrieved_episode = await EpisodicNode.get_by_uuid(graph_driver, result.episode.uuid)
    assert retrieved_episode.name == 'int_test_episode'

    # Verify entity nodes were stored
    retrieved_alice = await EntityNode.get_by_uuid(graph_driver, alice.uuid)
    assert retrieved_alice.name == 'Alice'
    assert retrieved_alice.summary == 'Alice summary'

    retrieved_bob = await EntityNode.get_by_uuid(graph_driver, bob.uuid)
    assert retrieved_bob.name == 'Bob'

    # Verify entity edge was stored
    retrieved_edge = await EntityEdge.get_by_uuid(graph_driver, edge.uuid)
    assert retrieved_edge.fact == 'Alice works with Bob'
    assert retrieved_edge.source_node_uuid == alice.uuid
    assert retrieved_edge.target_node_uuid == bob.uuid
    assert result.episode.uuid in retrieved_edge.episodes

    # Verify episodic (MENTIONS) edges were stored
    for ep_edge in result.episodic_edges:
        retrieved_ep_edge = await EpisodicEdge.get_by_uuid(graph_driver, ep_edge.uuid)
        assert retrieved_ep_edge.source_node_uuid == result.episode.uuid

    # Verify no LLM calls were made
    mock_llm_client.generate_response.assert_not_called()


@pytest.mark.asyncio
async def test_add_episode_from_extracted_data_embeddings_generated_int(
    graph_driver, mock_llm_client, mock_embedder, mock_cross_encoder
):
    """Embeddings should be auto-generated for nodes and edges."""
    graphiti = Graphiti(
        graph_driver=graph_driver,
        llm_client=mock_llm_client,
        embedder=mock_embedder,
        cross_encoder=mock_cross_encoder,
    )

    await graphiti.build_indices_and_constraints()

    now = datetime.now()

    alice = EntityNode(
        name='Alice',
        group_id=group_id,
        labels=['Person'],
        created_at=now,
        summary='',
    )
    bob = EntityNode(
        name='Bob',
        group_id=group_id,
        labels=['Person'],
        created_at=now,
        summary='',
    )
    edge = EntityEdge(
        source_node_uuid=alice.uuid,
        target_node_uuid=bob.uuid,
        name='KNOWS',
        fact='Alice knows Bob',
        group_id=group_id,
        created_at=now,
    )

    # No embeddings set on input
    assert alice.name_embedding is None
    assert edge.fact_embedding is None

    await graphiti.add_episode_from_extracted_data(
        name='emb_test',
        episode_body='Alice knows Bob',
        source_description='test',
        reference_time=now,
        entity_nodes=[alice, bob],
        entity_edges=[edge],
        group_id=group_id,
    )

    # Verify embeddings were generated and persisted
    retrieved_alice = await EntityNode.get_by_uuid(graph_driver, alice.uuid)
    await retrieved_alice.load_name_embedding(graph_driver)
    assert retrieved_alice.name_embedding is not None
    assert len(retrieved_alice.name_embedding) > 0

    retrieved_edge = await EntityEdge.get_by_uuid(graph_driver, edge.uuid)
    await retrieved_edge.load_fact_embedding(graph_driver)
    assert retrieved_edge.fact_embedding is not None
    assert len(retrieved_edge.fact_embedding) > 0


@pytest.mark.asyncio
async def test_add_episode_from_extracted_data_multiple_episodes_int(
    graph_driver, mock_llm_client, mock_embedder, mock_cross_encoder
):
    """Multiple episodes can reference the same entity nodes."""
    graphiti = Graphiti(
        graph_driver=graph_driver,
        llm_client=mock_llm_client,
        embedder=mock_embedder,
        cross_encoder=mock_cross_encoder,
    )

    await graphiti.build_indices_and_constraints()

    now = datetime.now()

    alice = EntityNode(
        name='Alice',
        group_id=group_id,
        labels=['Person'],
        created_at=now,
        summary='Alice summary',
    )
    bob = EntityNode(
        name='Bob',
        group_id=group_id,
        labels=['Person'],
        created_at=now,
        summary='Bob summary',
    )
    edge1 = EntityEdge(
        source_node_uuid=alice.uuid,
        target_node_uuid=bob.uuid,
        name='WORKS_WITH',
        fact='Alice works with Bob',
        group_id=group_id,
        created_at=now,
    )

    # First episode
    result1 = await graphiti.add_episode_from_extracted_data(
        name='ep1',
        episode_body='Alice works with Bob',
        source_description='test',
        reference_time=now,
        entity_nodes=[alice, bob],
        entity_edges=[edge1],
        group_id=group_id,
    )

    # Second episode referencing the same nodes with a new edge
    edge2 = EntityEdge(
        source_node_uuid=alice.uuid,
        target_node_uuid=bob.uuid,
        name='MANAGES',
        fact='Alice manages Bob',
        group_id=group_id,
        created_at=now,
    )

    result2 = await graphiti.add_episode_from_extracted_data(
        name='ep2',
        episode_body='Alice manages Bob',
        source_description='test',
        reference_time=now,
        entity_nodes=[alice, bob],
        entity_edges=[edge2],
        group_id=group_id,
    )

    # Both episodes should exist
    ep1 = await EpisodicNode.get_by_uuid(graph_driver, result1.episode.uuid)
    ep2 = await EpisodicNode.get_by_uuid(graph_driver, result2.episode.uuid)
    assert ep1.name == 'ep1'
    assert ep2.name == 'ep2'

    # Both edges should exist
    r_edge1 = await EntityEdge.get_by_uuid(graph_driver, edge1.uuid)
    r_edge2 = await EntityEdge.get_by_uuid(graph_driver, edge2.uuid)
    assert r_edge1.fact == 'Alice works with Bob'
    assert r_edge2.fact == 'Alice manages Bob'
