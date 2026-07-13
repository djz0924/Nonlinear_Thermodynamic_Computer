import argparse
import numpy as np
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--num-neurons", type=int, default=256)
    ap.add_argument("--num-reservoirs", type=int, default=3)
    ap.add_argument("--num-conditions", type=int, default=1)
    args = ap.parse_args()

    df = pd.read_csv(args.features)
    X = df.drop(columns=["index", "label"]).to_numpy(dtype=np.float64)

    block = 3 * args.num_neurons
    total_blocks = args.num_reservoirs * args.num_conditions

    print(f"Samples={X.shape[0]}")
    print(f"Feature_dim={X.shape[1]}")
    print(f"Block_dim={block}")
    print(f"Blocks={total_blocks}")

    blocks = []
    for b in range(total_blocks):
        xb = X[:, b*block:(b+1)*block]
        blocks.append(xb)

    for i in range(total_blocks):
        for j in range(i+1, total_blocks):
            a = blocks[i].reshape(-1)
            b = blocks[j].reshape(-1)
            corr = np.corrcoef(a, b)[0, 1]
            mse = np.mean((a - b) ** 2)
            print(f"block {i} vs {j}: corr={corr:.6f}, mse={mse:.6e}")

if __name__ == "__main__":
    main()
