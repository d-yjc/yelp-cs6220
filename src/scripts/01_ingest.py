"""Stream raw Yelp JSON -> compact restaurant-only parquet (selection + projection)."""
import duckdb, json, pathlib
D = pathlib.Path(__file__).resolve().parents[2] / "data"
P = D / "parquet"
P.mkdir(parents=True, exist_ok=True)  # git keeps only data/.gitkeep; DuckDB's COPY TO does not create folders
(D.parent / "results").mkdir(exist_ok=True)
con = duckdb.connect()
con.execute("SET memory_limit='10GB'; SET preserve_insertion_order=false")
j = lambda n: f"read_json('{D}/yelp_academic_dataset_{n}.json', format='unstructured', maximum_object_size=50000000"

con.execute(f"""COPY (SELECT business_id, name, city, state, latitude, longitude, stars, review_count,
  attributes, categories FROM {j('business')}) WHERE categories LIKE '%Restaurants%')
  TO '{P}/business.parquet'""")
con.execute(f"CREATE VIEW b AS SELECT business_id FROM '{P}/business.parquet'")
# text kept in a separate file: only read back for error inspection
con.execute(f"""COPY (SELECT review_id, user_id, r.business_id, stars::TINYINT stars, date::TIMESTAMP date, text
  FROM {j('review')}, columns={{review_id:'VARCHAR',user_id:'VARCHAR',business_id:'VARCHAR',stars:'DOUBLE',date:'VARCHAR',text:'VARCHAR'}}) r
  SEMI JOIN b USING (business_id)) TO '{P}/reviews_full.parquet'""")
con.execute(f"COPY (SELECT * EXCLUDE text FROM '{P}/reviews_full.parquet') TO '{P}/reviews.parquet'")
con.execute(f"""COPY (SELECT user_id, yelping_since::TIMESTAMP yelping_since, elite
  FROM {j('user')}, columns={{user_id:'VARCHAR',yelping_since:'VARCHAR',elite:'VARCHAR'}})
  WHERE user_id IN (SELECT DISTINCT user_id FROM '{P}/reviews.parquet')) TO '{P}/users.parquet'""")
con.execute(f"""COPY (SELECT business_id, unnest(string_split(date, ', '))::TIMESTAMP ts
  FROM {j('checkin')}, columns={{business_id:'VARCHAR',date:'VARCHAR'}}) SEMI JOIN b USING (business_id))
  TO '{P}/checkin.parquet'""")

stats = {k: con.execute(q).fetchone()[0] for k, q in {
  "all_reviews": f"SELECT count(*) FROM {j('review')}, columns={{review_id:'VARCHAR'}})",
  "restaurants": f"SELECT count(*) FROM '{P}/business.parquet'",
  "restaurant_reviews": f"SELECT count(*) FROM '{P}/reviews.parquet'",
  "users": f"SELECT count(*) FROM '{P}/users.parquet'",
  "checkins": f"SELECT count(*) FROM '{P}/checkin.parquet'"}.items()}
print(stats)
assert stats["restaurants"] == 52268 and stats["restaurant_reviews"] == 4724471, stats
json.dump(stats, open(D.parent / "results/ingest.json", "w"), indent=1)
