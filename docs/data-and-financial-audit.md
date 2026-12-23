# Data and Financial Audit

## Dataset

- 10,324 line items and 33 original columns.
- 7,030 unique ASN/DN shipment groups.
- 1,450 multi-line shipment groups.
- 5,991 eligible shipments.
- 1,039 excluded shipments.
- 1,196 eligible multi-line shipments.

## Aggregation Rules

Freight and weight are counted once per shipment.
Insurance is summed across all shipment line items.
Reference identifiers must resolve to the first
line of the same shipment.

Eligibility requires a valid shipment identity,
one first line, one numeric freight value,
one positive numeric weight, complete insurance,
and consistent required shipment attributes.

## Exclusions

| Reason | Shipments |
|---|---:|
| Missing or ambiguous freight and weight | 626 |
| Missing or ambiguous freight | 185 |
| Incomplete insurance | 183 |
| Missing or ambiguous weight | 14 |
| Freight and insurance | 12 |
| Freight, weight and insurance | 9 |
| Weight and insurance | 9 |
| Non-positive weight | 1 |
| Total | 1,039 |

## Financial Identity

Shipment logistics cost equals freight plus the
sum of insurance across all associated line items.

Freight: $67,540,938.75

Insurance: $2,239,504.64

Total: $69,780,443.39

For the 5,991 comparable historical records:

- Historical cost total: $69,320,088.54
- Corrected cost total: $69,780,443.39
- Accounting difference: $460,354.85
- Shipments with increased recorded cost: 1,192

The difference represents omitted insurance
expenditure, not cost savings.

## Limitations

Eligibility filtering may change the distribution
of shipment modes, countries and cost characteristics.

Total pack quantity combines recorded pack counts
that may represent heterogeneous products.
