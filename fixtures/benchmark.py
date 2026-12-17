"""Write a sparse Parquet file with real page headers and zero-valued int64 data."""

import os
import shutil
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


class Sparse:
    closed = False

    def __init__(self, stream):
        self.stream = stream

    def write(self, data):
        if self.stream.tell() + len(data) > 10_010_000_000:
            raise OSError("Fixture exceeds 10.01 GB")
        nonzero = bytes(data).rstrip(b"\0") if len(data) >= 65536 else data
        self.stream.write(nonzero)
        self.stream.seek(len(data) - len(nonzero), 1)
        return len(data)

    def tell(self):
        return self.stream.tell()


if __name__ == "__main__":
    batch = pa.table({"value": np.zeros(2_500_000, dtype="int64")})
    with open(sys.argv[1], "xb") as file:
        if (
            shutil.disk_usage(os.path.dirname(os.path.abspath(file.name))).free
            < 20_000_000_000
        ):
            raise OSError("Insufficient free space")
        with pq.ParquetWriter(
            Sparse(file),
            batch.schema,
            compression="NONE",
            use_dictionary=False,
            data_page_size=24000000,
            max_rows_per_page=2500000,
        ) as writer:
            for i in range(500):
                writer.write_table(batch, row_group_size=len(batch))
                if os.fstat(file.fileno()).st_blocks * 512 > 128_000_000:
                    raise OSError("File system has no sparse support")
    pf = pq.ParquetFile(sys.argv[1])
    print(pf.metadata.num_rows, pf.num_row_groups, pf.metadata.serialized_size)
    for i in (0, 250, 499):
        assert pf.read_row_group(i).column(0)[-1].as_py() == 0
