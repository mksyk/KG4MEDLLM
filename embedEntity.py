#为每个节点关于name做embedding，模型使用bge-m3.生成的向量存储到数据库中
import json
import requests
import logging
from typing import List, Dict, Any
from neo4j import GraphDatabase
import time
import config

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class Neo4jVectorProcessor:
    def __init__(self, neo4j_uri: str, neo4j_user: str, neo4j_password: str, ollama_url: str):
        """
        初始化处理器
        
        Args:
            neo4j_uri: Neo4j数据库连接URI
            neo4j_user: Neo4j用户名
            neo4j_password: Neo4j密码
            ollama_url: Ollama服务地址
        """
        self.neo4j_driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
        self.ollama_url = ollama_url
        
    def close(self):
        """关闭数据库连接"""
        self.neo4j_driver.close()
    
    def query_all_nodes_to_json(self, output_file: str) -> bool:
        """
        从Neo4j查询所有节点的name属性并保存到JSON文件
        
        Args:
            output_file: 输出JSON文件名
            
        Returns:
            bool: 操作是否成功
        """
        try:
            with self.neo4j_driver.session() as session:
                # 查询所有具有name属性的节点
                query = """
                MATCH (n)
                WHERE n.name IS NOT NULL
                RETURN n.name as name, id(n) as node_id
                """
                result = session.run(query)
                
                nodes = []
                for record in result:
                    nodes.append({
                        "node_id": record["node_id"],
                        "name": record["name"]
                    })
                
                # 保存到JSON文件
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(nodes, f, ensure_ascii=False, indent=2)
                
                logger.info(f"成功查询到 {len(nodes)} 个节点，已保存到 {output_file}")
                return True
                
        except Exception as e:
            logger.error(f"查询节点失败: {e}")
            return False
    
    def generate_embeddings(self, input_file: str, output_file: str) -> bool:
        """
        使用Ollama的bge-m3模型生成embedding并保存
        
        Args:
            input_file: 输入JSON文件名
            output_file: 输出JSON文件名
            
        Returns:
            bool: 操作是否成功
        """
        try:
            # 读取节点数据
            with open(input_file, 'r', encoding='utf-8') as f:
                nodes = json.load(f)
            # nodes = nodes[:5]
            embeddings = []
            
            for i, node in enumerate(nodes):
                name = node["name"]
                
                # 调用Ollama生成embedding
                payload = {
                    "model": "bge-m3",
                    "prompt": name,
                    "options":{
                        "main_gpu":3 #在这里选GPU
                    }
                }
                
                try:
                    response = requests.post(
                        f"{self.ollama_url}/api/embeddings",
                        json=payload,
                        timeout=60
                    )
                    response.raise_for_status()
                    
                    # 解析响应
                    result = response.json()
                    embedding = result.get("embedding")
                    
                    if embedding:
                        embeddings.append({
                            "node_id": node["node_id"],
                            "name": name,
                            "embedding": embedding
                        })
                        logger.info(f"成功生成第 {i+1}/{len(nodes)} 个节点的embedding")
                    else:
                        logger.warning(f"节点 '{name}' 未返回embedding")
                    
                    # 添加延迟避免请求过快
                    time.sleep(0.1)
                    
                except requests.exceptions.RequestException as e:
                    logger.error(f"生成节点 '{name}' 的embedding失败: {e}")
                    continue
            
            # 保存embedding到JSON文件
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(embeddings, f, ensure_ascii=False, indent=2)
            
            logger.info(f"成功生成 {len(embeddings)} 个embedding，已保存到 {output_file}")
            return len(embeddings) > 0
            
        except Exception as e:
            logger.error(f"生成embedding失败: {e}")
            return False
    
    def update_neo4j_with_embeddings(self, embeddings_file: str) -> bool:
        """
        将embedding更新到Neo4j数据库
        
        Args:
            embeddings_file: embedding数据文件
            
        Returns:
            bool: 操作是否成功
        """
        try:
            # 读取embedding数据
            with open(embeddings_file, 'r', encoding='utf-8') as f:
                embeddings = json.load(f)
            
            with self.neo4j_driver.session() as session:
                success_count = 0
                
                for i, item in enumerate(embeddings):
                    node_id = item["node_id"]
                    embedding = item["embedding"]
                    name = item["name"]
                    
                    # 更新节点的embedding属性
                    query = """
                    MATCH (n)
                    WHERE id(n) = $node_id
                    SET n.embedding = $embedding
                    RETURN n.name as name
                    """
                    
                    try:
                        result = session.run(query, {
                            "node_id": node_id,
                            "embedding": embedding
                        })
                        
                        # 验证更新是否成功
                        record = result.single()
                        if record:
                            success_count += 1
                            logger.info(f"成功更新第 {i+1}/{len(embeddings)} 个节点的embedding: {name}")
                        else:
                            logger.warning(f"未找到节点ID {node_id}，更新失败")
                            
                    except Exception as e:
                        logger.error(f"更新节点 {node_id} 失败: {e}")
                        continue
            
            logger.info(f"成功更新 {success_count}/{len(embeddings)} 个节点的embedding")
            return success_count > 0
            
        except Exception as e:
            logger.error(f"更新Neo4j失败: {e}")
            return False
    
    def process_pipeline(self, nodes_file: str , embeddings_file: str) -> bool:
        """
        执行完整的处理流水线
        
        Args:
            nodes_file: 节点数据文件
            embeddings_file: embedding数据文件
            
        Returns:
            bool: 整个流程是否成功
        """
        logger.info("开始执行知识图谱向量化流水线...")
        
        # 步骤1: 查询节点并保存
        if not self.query_all_nodes_to_json(nodes_file):
            logger.error("步骤1失败: 查询节点数据失败")
            return False
        
        # 步骤2: 生成embedding
        if not self.generate_embeddings(nodes_file, embeddings_file):
            logger.error("步骤2失败: 生成embedding失败")
            return False
        
        # 步骤3: 更新到数据库
        if not self.update_neo4j_with_embeddings(embeddings_file):
            logger.error("步骤3失败: 更新数据库失败")
            return False
        
        logger.info("知识图谱向量化流水线执行完成！")
        return True


def main():
    """主函数示例"""
    # 配置参数 - 请根据你的实际环境修改
    NEO4J_URI = config.NEO4J_URI  # Neo4j连接地址
    NEO4J_USER = config.NEO4J_USER                 # Neo4j用户名
    NEO4J_PASSWORD = config.NEO4J_PASSWORD         # Neo4j密码
    OLLAMA_URL = config.OLLAMA_URL  # Ollama服务地址
    
    # 创建处理器实例
    processor = Neo4jVectorProcessor(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, OLLAMA_URL)
    
    try:
        # 执行完整流水线
        success = processor.process_pipeline(config.NODES_FILE, config.EMBEDDINGS_FILE)
        
        if success:
            print("✅ 处理完成！")
        else:
            print("❌ 处理失败，请检查日志")
            
    finally:
        processor.close()


if __name__ == "__main__":
    main()