# How much policy value is hidden by clipping?

The [Go sensitivity analysis](../engines/main.go) uses the complete action distributions to separate unsupported target mass from the mass removed by clipping. It also recomputes the estimate after deleting each session and reports the most influential deletion.

```sh
go run ./engines -caps 0.5,1,2,5 -lower 0 -upper 1 < examples/input.json
go test ./engines
```

With a cap of 0.5 the example has no unsupported actions but loses 0.53125 of target mass through clipping. The estimated contribution from retained mass is 0.2375. Under rewards bounded between zero and one, the corresponding plug-in endpoints are 0.2375 and 0.76875.

## Accounting identity

For action a, let b be its logging probability and p its target probability. At clipping cap c, the retained probability is min(p, cb). If b is zero all of p is unsupported. Otherwise the loss from clipping is max(p − cb, 0). Summing those three components over actions gives one for each context.

```mermaid
flowchart TD
    A[Full action distributions] --> B[Unsupported mass]
    A --> C[Supported clipping loss]
    A --> D[Weight on sampled action]
    D --> E[Clipped reward contribution]
    E --> F[Session deletion analysis]
    E --> G[Plug-in endpoints]
    B --> G
    C --> G
```

For each decision the observed contribution is the logged reward times the clipped ratio. Add the excluded mass times the minimum or maximum reward to the average contribution to obtain the endpoints. These endpoints bound the missing contribution in expectation under correct logging probabilities and the specified reward range. They are **not confidence intervals**. Random variation in the retained contribution can move the endpoints outside the reward range.

## Session sensitivity

A delete-one jackknife removes all decisions for a session and divides the retained weighted reward by the remaining decision count. Its standard error uses the squared deviations of the deletion estimates from their mean. It requires independent sessions for a sampling interpretation. The output is null with fewer than two sessions. A self-normalized estimate is null when all sampled weights vanish.

Session labels must be nonempty strings. The engine accepts zero support for an unobserved action to quantify excluded mass. A sampled action with zero logging probability is always an error. The Python cross-fitted evaluator requires full target support. Its estimates answer a different question.
