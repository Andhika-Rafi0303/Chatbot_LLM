import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
from langchain.prompts import PromptTemplate
from langchain_community.llms import Ollama
from langchain.embeddings import HuggingFaceEmbeddings, OllamaEmbeddings
from langchain.vectorstores import FAISS
from langchain.schema import Document
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_similarity
import torch
import json
import tempfile
import os
import logging
from typing import Dict, List, Tuple, Any
import warnings

warnings.filterwarnings("ignore", category=Warning)

class GraphRAG_System:
    """
    GraphRAG system untuk analisis data terstruktur dengan pendekatan graph-based.
    Mengubah data CSV/Excel menjadi knowledge graph dan melakukan analisis mendalam.
    """
    
    def __init__(self):
        self.graph = nx.Graph()
        self.vectorstore = None
        self.embeddings = None
        self.data = None
        self.entities = {}
        self.relationships = {}
        self.communities = {}
        self.embedding_cache = {}
        
    def load_structured_data(self, file_path: str, file_type: str = "csv") -> pd.DataFrame:
        """Load structured data from CSV or Excel files."""
        try:
            if file_type.lower() == "csv":
                self.data = pd.read_csv(file_path)
            elif file_type.lower() in ["xlsx", "xls"]:
                self.data = pd.read_excel(file_path)
            else:
                raise ValueError(f"Unsupported file type: {file_type}")
                
            logging.info(f"Data loaded successfully: {self.data.shape[0]} rows, {self.data.shape[1]} columns")
            return self.data
            
        except Exception as e:
            logging.error(f"Error loading data: {str(e)}")
            raise
    
    def setup_embeddings(self, embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """Setup embedding model untuk graph analysis."""
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            
            # Default ke HuggingFace model
            self.embeddings = HuggingFaceEmbeddings(
                model_name=embedding_model,
                model_kwargs={'device': device},
                encode_kwargs={'normalize_embeddings': True}
            )
            
            logging.info(f"Embeddings setup completed with model: {embedding_model}")
            
        except Exception as e:
            logging.error(f"Error setting up embeddings: {str(e)}")
            raise
    
    def extract_entities(self, text_columns: List[str], categorical_columns: List[str] = None) -> Dict:
        """Extract entities from structured data."""
        if self.data is None:
            raise ValueError("No data loaded. Please load data first.")
            
        entities = {}
        
        # Extract dari text columns
        for col in text_columns:
            if col in self.data.columns:
                unique_values = self.data[col].dropna().unique()
                entities[f"{col}_entities"] = [str(val) for val in unique_values if str(val).strip()]
        
        # Extract dari categorical columns
        if categorical_columns:
            for col in categorical_columns:
                if col in self.data.columns:
                    unique_values = self.data[col].dropna().unique()
                    entities[f"{col}_categories"] = [str(val) for val in unique_values]
        
        # Numeric entities (untuk range analysis)
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            stats = self.data[col].describe()
            entities[f"{col}_numeric"] = {
                'min': stats['min'],
                'max': stats['max'],
                'mean': stats['mean'],
                'std': stats['std']
            }
        
        self.entities = entities
        logging.info(f"Extracted {len(entities)} entity types")
        return entities
    
    def build_knowledge_graph(self, relationship_rules: Dict = None) -> nx.Graph:
        """Build knowledge graph dari structured data."""
        if self.data is None:
            raise ValueError("No data loaded.")
            
        self.graph = nx.Graph()
        
        # Default relationship rules
        if relationship_rules is None:
            relationship_rules = self._generate_default_relationships()
        
        # Add nodes untuk setiap row
        for idx, row in self.data.iterrows():
            node_id = f"record_{idx}"
            node_attrs = {}
            
            # Add semua column values sebagai node attributes
            for col, val in row.items():
                if pd.notna(val):
                    node_attrs[col] = str(val)
            
            self.graph.add_node(node_id, **node_attrs)
        
        # Build relationships berdasarkan rules
        self._build_relationships(relationship_rules)
        
        logging.info(f"Knowledge graph built: {len(self.graph.nodes)} nodes, {len(self.graph.edges)} edges")
        return self.graph
    
    def _generate_default_relationships(self) -> Dict:
        """Generate default relationship rules berdasarkan data types."""
        rules = {}
        
        if self.data is None:
            return rules
            
        # Categorical relationships
        categorical_cols = self.data.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            rules[f"same_{col}"] = {
                'type': 'categorical_match',
                'column': col,
                'weight': 1.0
            }
        
        # Numeric similarity relationships
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            rules[f"similar_{col}"] = {
                'type': 'numeric_similarity',
                'column': col,
                'threshold': 0.1,  # 10% similarity threshold
                'weight': 0.5
            }
        
        return rules
    
    def _build_relationships(self, rules: Dict):
        """Build relationships antar nodes berdasarkan rules."""
        nodes = list(self.graph.nodes(data=True))
        
        for rule_name, rule_config in rules.items():
            rule_type = rule_config['type']
            column = rule_config['column']
            weight = rule_config.get('weight', 1.0)
            
            if rule_type == 'categorical_match':
                self._add_categorical_edges(nodes, column, weight, rule_name)
            elif rule_type == 'numeric_similarity':
                threshold = rule_config.get('threshold', 0.1)
                self._add_numeric_similarity_edges(nodes, column, weight, threshold, rule_name)
    
    def _add_categorical_edges(self, nodes: List, column: str, weight: float, rule_name: str):
        """Add edges berdasarkan categorical matching."""
        for i, (node1_id, node1_attrs) in enumerate(nodes):
            for j, (node2_id, node2_attrs) in enumerate(nodes[i+1:], i+1):
                if column in node1_attrs and column in node2_attrs:
                    if node1_attrs[column] == node2_attrs[column]:
                        self.graph.add_edge(
                            node1_id, node2_id,
                            weight=weight,
                            relationship=rule_name,
                            shared_value=node1_attrs[column]
                        )
    
    def _add_numeric_similarity_edges(self, nodes: List, column: str, weight: float, threshold: float, rule_name: str):
        """Add edges berdasarkan numeric similarity."""
        for i, (node1_id, node1_attrs) in enumerate(nodes):
            for j, (node2_id, node2_attrs) in enumerate(nodes[i+1:], i+1):
                if column in node1_attrs and column in node2_attrs:
                    try:
                        val1 = float(node1_attrs[column])
                        val2 = float(node2_attrs[column])
                        
                        # Calculate relative similarity
                        if val1 != 0:
                            similarity = 1 - abs(val1 - val2) / abs(val1)
                        else:
                            similarity = 1 if val2 == 0 else 0
                        
                        if similarity >= (1 - threshold):
                            self.graph.add_edge(
                                node1_id, node2_id,
                                weight=weight * similarity,
                                relationship=rule_name,
                                similarity=similarity
                            )
                    except (ValueError, TypeError):
                        continue
    
    def detect_communities(self, algorithm: str = "louvain") -> Dict:
        """Detect communities dalam graph."""
        if len(self.graph.nodes) == 0:
            return {}
        
        try:
            if algorithm == "louvain":
                import community as community_louvain
                partition = community_louvain.best_partition(self.graph)
            elif algorithm == "greedy":
                communities = nx.community.greedy_modularity_communities(self.graph)
                partition = {}
                for i, community in enumerate(communities):
                    for node in community:
                        partition[node] = i
            else:
                raise ValueError(f"Unsupported algorithm: {algorithm}")
            
            # Group nodes by community
            communities = {}
            for node, community_id in partition.items():
                if community_id not in communities:
                    communities[community_id] = []
                communities[community_id].append(node)
            
            self.communities = communities
            logging.info(f"Detected {len(communities)} communities")
            return communities
            
        except Exception as e:
            logging.error(f"Error detecting communities: {str(e)}")
            return {}
    
    def create_graph_embeddings(self) -> Dict:
        """Create embeddings untuk graph nodes."""
        if not self.embeddings:
            raise ValueError("Embeddings not setup. Call setup_embeddings() first.")
        
        node_embeddings = {}
        
        for node_id, node_attrs in self.graph.nodes(data=True):
            # Create text representation dari node attributes
            text_repr = " ".join([f"{k}: {v}" for k, v in node_attrs.items() if isinstance(v, str)])
            
            if text_repr and node_id not in self.embedding_cache:
                embedding = self.embeddings.embed_query(text_repr)
                node_embeddings[node_id] = embedding
                self.embedding_cache[node_id] = embedding
            elif node_id in self.embedding_cache:
                node_embeddings[node_id] = self.embedding_cache[node_id]
        
        return node_embeddings
    
    def setup_vector_retrieval(self, top_k: int = 5):
        """Setup vector-based retrieval untuk graph nodes."""
        if not self.embeddings:
            raise ValueError("Embeddings not setup.")
        
        # Create documents dari graph nodes
        documents = []
        for node_id, node_attrs in self.graph.nodes(data=True):
            # Create comprehensive text representation
            text_parts = []
            for key, value in node_attrs.items():
                text_parts.append(f"{key}: {value}")
            
            # Add community information if available
            if self.communities:
                for comm_id, comm_nodes in self.communities.items():
                    if node_id in comm_nodes:
                        text_parts.append(f"community: {comm_id}")
                        break
            
            # Add centrality information
            try:
                centrality = nx.degree_centrality(self.graph)[node_id]
                text_parts.append(f"centrality: {centrality:.3f}")
            except:
                pass
            
            doc_text = " | ".join(text_parts)
            doc = Document(
                page_content=doc_text,
                metadata={"node_id": node_id, "node_attrs": node_attrs}
            )
            documents.append(doc)
        
        # Create vectorstore
        if documents:
            self.vectorstore = FAISS.from_documents(documents, self.embeddings)
            logging.info(f"Vector retrieval setup completed with {len(documents)} documents")
        else:
            logging.warning("No documents created for vector retrieval")
    
    def get_retrieval_chain(self, ollama_model: str = "llama2", stream_handler=None):
        """Create retrieval QA chain untuk graph analysis."""
        if not self.vectorstore:
            raise ValueError("Vector retrieval not setup. Call setup_vector_retrieval() first.")
        
        # Setup LLM
        llm = Ollama(
            model=ollama_model,
            temperature=0.2,
            base_url="http://localhost:11434",
            callbacks=[stream_handler] if stream_handler else None
        )
        
        # Custom prompt untuk graph analysis
        template = """
        You are analyzing a knowledge graph built from structured data. 
        
        Graph Context: {context}
        
        Question: {question}
        
        Please provide a comprehensive analysis considering:
        1. Node relationships and patterns
        2. Community structures if mentioned
        3. Centrality and importance metrics
        4. Data patterns and anomalies
        5. Insights from the graph structure
        
        Base your answer on the provided graph context and explain any relationships or patterns you identify.
        """
        
        prompt = PromptTemplate(
            template=template,
            input_variables=["context", "question"]
        )
        
        from langchain.chains import RetrievalQA
        
        return RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=self.vectorstore.as_retriever(search_kwargs={"k": 10}),
            return_source_documents=True,
            chain_type_kwargs={"prompt": prompt}
        )
    
    def analyze_graph_structure(self) -> Dict:
        """Analyze struktur graph dan return insights."""
        if len(self.graph.nodes) == 0:
            return {"error": "No graph data available"}
        
        analysis = {
            "basic_stats": {
                "nodes": len(self.graph.nodes),
                "edges": len(self.graph.edges),
                "density": nx.density(self.graph),
                "is_connected": nx.is_connected(self.graph)
            },
            "centrality": {
                "degree": dict(nx.degree_centrality(self.graph)),
                "betweenness": dict(nx.betweenness_centrality(self.graph)),
                "closeness": dict(nx.closeness_centrality(self.graph))
            }
        }
        
        # Add clustering coefficient
        try:
            analysis["clustering"] = nx.average_clustering(self.graph)
        except:
            analysis["clustering"] = 0
        
        # Add community info
        if self.communities:
            analysis["communities"] = {
                "count": len(self.communities),
                "sizes": {f"community_{k}": len(v) for k, v in self.communities.items()}
            }
        
        return analysis
    
    def visualize_graph(self, layout: str = "spring", figsize: Tuple = (12, 8)) -> go.Figure:
        """Create interactive graph visualization."""
        if len(self.graph.nodes) == 0:
            return None
        
        # Calculate layout
        if layout == "spring":
            pos = nx.spring_layout(self.graph, k=3, iterations=50)
        elif layout == "circular":
            pos = nx.circular_layout(self.graph)
        elif layout == "kamada_kawai":
            pos = nx.kamada_kawai_layout(self.graph)
        else:
            pos = nx.spring_layout(self.graph)
        
        # Extract node dan edge data
        node_x, node_y = [], []
        node_info = []
        node_colors = []
        
        for node in self.graph.nodes():
            x, y = pos[node]
            node_x.append(x)
            node_y.append(y)
            
            # Node info untuk hover
            node_attrs = self.graph.nodes[node]
            info_text = f"Node: {node}<br>"
            for key, value in node_attrs.items():
                info_text += f"{key}: {value}<br>"
            node_info.append(info_text)
            
            # Color berdasarkan community
            color = 0
            if self.communities:
                for comm_id, comm_nodes in self.communities.items():
                    if node in comm_nodes:
                        color = comm_id
                        break
            node_colors.append(color)
        
        # Edge traces
        edge_x, edge_y = [], []
        for edge in self.graph.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
        
        # Create figure
        fig = go.Figure()
        
        # Add edges
        fig.add_trace(go.Scatter(
            x=edge_x, y=edge_y,
            line=dict(width=0.5, color='#888'),
            hoverinfo='none',
            mode='lines',
            name='Relationships'
        ))
        
        # Add nodes
        fig.add_trace(go.Scatter(
            x=node_x, y=node_y,
            mode='markers',
            hoverinfo='text',
            text=node_info,
            marker=dict(
                showscale=True,
                colorscale="Viridis",
                color=node_colors,
                size=10,
                colorbar=dict(
                    thickness=15,
                    len=0.5,
                    x=1.02,
                    title="Community"
                )
            ),
            name='Nodes'
        ))
        
        fig.update_layout(
            title="Knowledge Graph Visualization",
            titlefont_size=16,
            showlegend=False,
            hovermode='closest',
            margin=dict(b=20,l=5,r=5,t=40),
            annotations=[ dict(
                text="Graph visualization of structured data relationships",
                showarrow=False,
                xref="paper", yref="paper",
                x=0.005, y=-0.002,
                xanchor='left', yanchor='bottom',
                font=dict(color="#888", size=12)
            )],
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
        )
        
        return fig
    
    def get_insights_summary(self) -> str:
        """Generate comprehensive insights summary."""
        if not self.data is not None:
            return "No data available for analysis."
        
        analysis = self.analyze_graph_structure()
        
        summary_parts = [
            "=== GRAPHRAG ANALYSIS SUMMARY ===\n",
            f"📊 DATA OVERVIEW",
            f"• Dataset: {self.data.shape[0]} records, {self.data.shape[1]} features",
            f"• Graph: {analysis['basic_stats']['nodes']} nodes, {analysis['basic_stats']['edges']} edges",
            f"• Density: {analysis['basic_stats']['density']:.3f}",
            f"• Connected: {'Yes' if analysis['basic_stats']['is_connected'] else 'No'}",
            f"• Clustering: {analysis.get('clustering', 0):.3f}\n",
        ]
        
        if 'communities' in analysis:
            summary_parts.extend([
                f"🏘️ COMMUNITY STRUCTURE",
                f"• Total Communities: {analysis['communities']['count']}",
            ])
            for comm_name, size in analysis['communities']['sizes'].items():
                summary_parts.append(f"• {comm_name}: {size} nodes")
            summary_parts.append("")
        
        # Top central nodes
        if analysis['centrality']['degree']:
            top_nodes = sorted(
                analysis['centrality']['degree'].items(), 
                key=lambda x: x[1], 
                reverse=True
            )[:5]
            
            summary_parts.extend([
                f"🌟 MOST CENTRAL NODES (by connections)",
            ])
            for node, centrality in top_nodes:
                summary_parts.append(f"• {node}: {centrality:.3f}")
            summary_parts.append("")
        
        # Entity summary
        if self.entities:
            summary_parts.extend([
                f"🏷️ EXTRACTED ENTITIES",
                f"• Total Entity Types: {len(self.entities)}",
            ])
            for entity_type, entities in self.entities.items():
                if isinstance(entities, list):
                    summary_parts.append(f"• {entity_type}: {len(entities)} unique values")
                else:
                    summary_parts.append(f"• {entity_type}: Statistical summary")
        
        return "\n".join(summary_parts)


# Streamlit helper functions
def initialize_graphrag():
    """Initialize GraphRAG system dalam Streamlit session state."""
    if 'graphrag_system' not in st.session_state:
        st.session_state.graphrag_system = GraphRAG_System()

def process_uploaded_file(uploaded_file, file_type: str = "csv") -> bool:
    """Process uploaded structured data file."""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_type}") as tmp_file:
            tmp_file.write(uploaded_file.getbuffer())
            tmp_file_path = tmp_file.name
        
        # Load data
        st.session_state.graphrag_system.load_structured_data(tmp_file_path, file_type)
        
        # Cleanup
        os.unlink(tmp_file_path)
        
        return True
    except Exception as e:
        st.error(f"Error processing file: {str(e)}")
        return False