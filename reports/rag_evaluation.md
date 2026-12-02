# Kaikau SOYA — question-set evaluation

120 questions across biology, biochemistry, proteins, nutrition, flavour, processing, food innovation, markets, cost and citations.

| Metric | Value |
|---|---|
| Routing accuracy (expected tool intent detected) | 100.0% |
| Retrieval hit@5 (relevant collection in top 5) | 89.2% |
| Retrieval MRR@10 | 0.799 |

## By intent

| Intent | n | Routing | Hit@5 |
|---|---|---|---|
| citations | 2 | 100% | 100% |
| cost | 2 | 100% | 100% |
| ingredient | 7 | 100% | 71% |
| mandi_market | 10 | 100% | 100% |
| market_drivers | 7 | 100% | 57% |
| nutrition | 16 | 100% | 88% |
| price_forecast | 5 | 100% | 40% |
| processing | 26 | 100% | 96% |
| product_dev | 12 | 100% | 100% |
| science | 33 | 100% | 94% |

## Source types in top-5 results

| Type | Count |
|---|---|
| peer-reviewed / scholarly (Europe PMC) | 483 |
| commercial market research | 71 |
| curated synthesis | 40 |
| internal model report | 6 |

## Misses (13)

| Question | Expected intent | Detected | Hit@5 | Top-1 |
|---|---|---|---|---|
| Explain soybean protein at a molecular level | science | science | ✗ | biochemistry: The ribosomal protein P0 of soybean (Glycine max L. Merr.) has antigen |
| How many calories are in tofu? | nutrition | nutrition, ingredient | ✗ | food_innovation: Scoop on the new soy "ice creams" |
| How does soaking and cooking reduce antinutrients in soybean? | nutrition | nutrition | ✗ | protein_science: Traditional and Domestic Cooking Dramatically Reduce Estrogenic Isofla |
| What are the key parameters of low-moisture extrusion for TVP? | processing | ingredient, processing | ✗ | protein_science: Effect of screw speed and die temperature on physicochemical, textural |
| Which ingredients can be extracted from soybean? | ingredient | ingredient | ✗ | biochemistry: Microencapsulation of phenolic compounds extracted from soybean seed c |
| What are the uses of textured soy protein? | ingredient | ingredient, processing | ✗ | protein_science: Textured soy protein with meat odor as an ingredient for improving the |
| Forecast soybean prices for the next 15 days | price_forecast | price_forecast | ✗ | indian_agri_markets: Agriwatch Oil Seed & Oil Meal Monthly (2025-11) p.9 |
| What will the soybean price be next week? | price_forecast | price_forecast | ✗ | indian_agri_markets: Agriwatch Oil Seed & Oil Meal Monthly (2025-11) p.9 |
| What drives soybean crush margins? | market_drivers | market_drivers, cost | ✗ | indian_agri_markets: Agriwatch Oil Seed & Oil Meal Monthly (2024-11) p.14 |
| How do CBOT soybean futures influence Indian prices? | market_drivers | market_drivers | ✗ | indian_agri_markets: Agriwatch Oil Seed & Oil Meal Monthly (2024-11) p.11 |
| How do monsoon rains affect soybean supply? | market_drivers | market_drivers | ✗ | biology: How do drought and heat affect the response of soybean seed yield to e |
| What model is used to forecast soybean prices and how accurate is it? | price_forecast | price_forecast | ✗ | commodity_economics: An advanced wide-and-deep learning framework for soybean price forecas |
| What are the major soybean allergens? | science | science | ✗ | food_processing: Synthesis and degradation of the major allergens in developing and ger |

Note: retrieval relevance is judged at the collection level (automatic). Answer-level faithfulness with an LLM requires an API key and is not included in this offline run.