import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from nltk.tokenize import TweetTokenizer

df = pd.read_csv("tweets.csv")
graph_mention = nx.DiGraph()
tknzr = TweetTokenizer()

# pulling mention interactions
for index, tweet in df.iterrows(): 
    
    author = str(tweet["username"]).lower()
    text = str(tweet["tweets"])
    
    graph_mention.add_node(author)
    
    tokens = tknzr.tokenize(text)
    
    for token in tokens:
        if token.startswith('@'):
            
            mentioned_user = token[1:].lower()
            
            if mentioned_user != author:
                graph_mention.add_node(mentioned_user)
                graph_mention.add_edge(author, mentioned_user)

print("Number of nodes:", graph_mention.number_of_nodes())
print("Number of edges:", graph_mention.number_of_edges())


# rank the nodes by 'importance'
in_degree_dict = dict(graph_mention.in_degree())
pagerank_dict = nx.pagerank(graph_mention)

ranked_df = pd.DataFrame({
    "username": list(in_degree_dict.keys()),
    "mentions_received": list(in_degree_dict.values()),
    "pagerank": [pagerank_dict[user] for user in in_degree_dict]
})
ranked_df = ranked_df.sort_values(
    by="mentions_received",
    ascending=False
)

# identify the top 10 most important nodes
top10 = ranked_df.head(10) 
top10["pagerank"] = top10["pagerank"].round(6)

plt.figure(figsize=(8,4))
plt.axis('off')
table = plt.table(
    cellText=top10.values,
    colLabels=top10.columns,
    loc='center'
)
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1,1.5)

plt.title("Top 10 Most Mentioned Users")
plt.show()