from typing import Optional

import torch
from torch import Tensor
from torch.nn import Parameter

# 메시지 전달(aggregation) 기반 GNN 레이어를 만들기 위한 베이스 클래스
from torch_geometric.nn.conv import MessagePassing

from torch_geometric.nn.dense.linear import Linear
# 파라미터 초기화 함수 (벡터를 0으로 채움)
from torch_geometric.nn.inits import zeros

from torch_geometric.typing import (
    Adj,
    OptPairTensor,
    OptTensor,
    SparseTensor,
    torch_sparse, 
)
from torch_geometric.utils import add_remaining_self_loops
from torch_geometric.utils import add_self_loops as add_self_loops_fn
from torch_geometric.utils import (
    is_torch_sparse_tensor,
    scatter, # 인덱스별로 reduce(sum, mean 등) 연산을 수행
    spmm, # sparse matrix × dense matrix 곱
    to_edge_index, # sparse 표현을 (edge_index, value)로 변환.
)
# edge index로부터 노드의 개수를 추론하는 함수
from torch_geometric.utils.num_nodes import maybe_num_nodes
from torch_geometric.utils.sparse import set_sparse_value


@torch.jit._overload
def gcn_norm(  # noqa: F811
        edge_index, edge_weight, num_nodes, improved, add_self_loops, flow,
        dtype):
    # type: (Tensor, OptTensor, Optional[int], bool, bool, str, Optional[int]) -> OptPairTensor  # noqa
    pass


@torch.jit._overload
def gcn_norm(  # noqa: F811
        edge_index, edge_weight, num_nodes, improved, add_self_loops, flow,
        dtype):
    # type: (SparseTensor, OptTensor, Optional[int], bool, bool, str, Optional[int]) -> SparseTensor  # noqa
    pass



# GCN에서 사용하는 symmetric normalization를 계산하는 함수
# edge index와 edge weight 등을 input으로 받아서, normalize된 값들을 반환한다.
def gcn_norm(  # noqa: F811
    edge_index: Adj,
    edge_weight: OptTensor = None,
    num_nodes: Optional[int] = None,
    improved: bool = False,
    add_self_loops: bool = True,
    flow: str = "source_to_target",
    dtype: Optional[torch.dtype] = None,
):
    fill_value = 2. if improved else 1.

    ##### edge index가 SparseTensor일 경우: #####
    if isinstance(edge_index, SparseTensor):
        # 먼저 정사각행렬(node x node)이 맞는지 확인
        assert edge_index.size(0) == edge_index.size(1)

        # 지역변수 adj_t에 edge_index 값 할당
        adj_t = edge_index

        # edge_index가 비어있다면(value가 없다면) 값들을 1.0으로 채움
        if not adj_t.has_value():
            adj_t = adj_t.fill_value(1., dtype=dtype)

        # add_self_loops가 True일 경우, 대각 원소를 위에서 지정한 fill_value 값으로 채움
        if add_self_loops:
            adj_t = torch_sparse.fill_diag(adj_t, fill_value)


        # 각 행 또는 열의 합을 구해서 degree vector를 구함
        deg = torch_sparse.sum(adj_t, dim=1)
        # deg^(-1/2)계산.
        deg_inv_sqrt = deg.pow_(-0.5)
        # deg가 0이라 inf가 나온 경우에는 0으로 대체.
        deg_inv_sqrt.masked_fill_(deg_inv_sqrt == float('inf'), 0.)

        # 행렬의 왼쪽과 오른쪽에서 각각 deg^(-1/2)를 곱하는 것과 동일
        # D^(-1/2) * A * D^(-1/2) 구현. (희소 행렬 연산으로 효율적 처리)
        adj_t = torch_sparse.mul(adj_t, deg_inv_sqrt.view(-1, 1))
        adj_t = torch_sparse.mul(adj_t, deg_inv_sqrt.view(1, -1))


        # 정규화된 SparseTensor를 반환한다
        return adj_t


    ##### edge_index가 PyTorch의 torch.sparse 텐서인 경우 #####
    if is_torch_sparse_tensor(edge_index):
        # 먼저 정사각행렬인지 확인
        assert edge_index.size(0) == edge_index.size(1)

        # 현재 코드에서는 행렬 레이아웃 중 CSC은 지원하지 않음 (COO 등만 지원)
        if edge_index.layout == torch.sparse_csc:
            raise NotImplementedError("Sparse CSC matrices are not yet "
                                      "supported in 'gcn_norm'")

        # 지역변수 adj_t에 edge_index 값 할당
        adj_t = edge_index
        # self-loop 추가
        if add_self_loops:
            adj_t, _ = add_self_loops_fn(adj_t, None, fill_value, num_nodes)

        # sparse한 텐서인 edge_index를 (edge_index, value) 형식으로 변환.
        edge_index, value = to_edge_index(adj_t)
        col, row = edge_index[0], edge_index[1]

        # 각 노드(컬럼 인덱스)에 대해 value를 sum하여 degree를 계산
        deg = scatter(value, col, 0, dim_size=num_nodes, reduce='sum')
        # deg^(-1/2)계산.
        deg_inv_sqrt = deg.pow_(-0.5)
        # deg가 0이라 inf가 나온 경우에는 0으로 대체.
        deg_inv_sqrt.masked_fill_(deg_inv_sqrt == float('inf'), 0)
        # edge별로 정규화 계수를 곱해줌. 
        value = deg_inv_sqrt[row] * value * deg_inv_sqrt[col]

        # 기존 torch.sparse 텐서에 정규화된 값을 넣어 반환한다.
        return set_sparse_value(adj_t, value), None


    ##### 일반적인 edge_index (dense 2×E 텐서)인 경우: #####
    # 인자로 받아온 flow가 유효한지 확인
    assert flow in ['source_to_target', 'target_to_source']
    # num_nodes가 제공되지 않은 경우 edge_index로부터 노드 개수 추론
    num_nodes = maybe_num_nodes(edge_index, num_nodes)

    # self-loop 추가(이미 존재하면 중복 추가 안 함). edge_weight가 None이면 적절히 생성됨
    if add_self_loops:
        edge_index, edge_weight = add_remaining_self_loops(
            edge_index, edge_weight, fill_value, num_nodes)

    # 엣지 가중치가 없으면 모든 엣지의 weight를 1로 설정함
    if edge_weight is None:
        edge_weight = torch.ones((edge_index.size(1), ), dtype=dtype,
                                 device=edge_index.device)

    # edge_index가 (2, E)일 때, 일반적으로 [source_nodes, target_nodes] 구조
    row, col = edge_index[0], edge_index[1]
    # flow가 'source_to_target'이면, source 노드별 degree(또는 해당 방향 기준)를 col에 대해 합쳐 계산.
    idx = col if flow == 'source_to_target' else row
    # scatter로 인덱스별 합계(=degree)를 구함.
    deg = scatter(edge_weight, idx, dim=0, dim_size=num_nodes, reduce='sum')
     # deg^(-1/2)계산.
    deg_inv_sqrt = deg.pow_(-0.5)
    # deg가 0이라 inf가 나온 경우에는 0으로 대체.
    deg_inv_sqrt.masked_fill_(deg_inv_sqrt == float('inf'), 0)
    # edge의 weight를 symmetric하게 정규화
    edge_weight = deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]

    # 정규화된 edge_index와 edge_weight를 반환한다.
    return edge_index, edge_weight



# \hat{A}에 self-loop를 넣고 symmetric normalization을 적용한 뒤 feature × weight 를 곱해 메시지 전달하는 GCN layer
class GCNConv(MessagePassing):
    r"""The graph convolutional operator from the `"Semi-supervised
    Classification with Graph Convolutional Networks"
    <https://arxiv.org/abs/1609.02907>`_ paper.

    .. math::
        \mathbf{X}^{\prime} = \mathbf{\hat{D}}^{-1/2} \mathbf{\hat{A}}
        \mathbf{\hat{D}}^{-1/2} \mathbf{X} \mathbf{\Theta},

    where :math:`\mathbf{\hat{A}} = \mathbf{A} + \mathbf{I}` denotes the
    adjacency matrix with inserted self-loops and
    :math:`\hat{D}_{ii} = \sum_{j=0} \hat{A}_{ij}` its diagonal degree matrix.
    The adjacency matrix can include other values than :obj:`1` representing
    edge weights via the optional :obj:`edge_weight` tensor.

    Its node-wise formulation is given by:

    .. math::
        \mathbf{x}^{\prime}_i = \mathbf{\Theta}^{\top} \sum_{j \in
        \mathcal{N}(i) \cup \{ i \}} \frac{e_{j,i}}{\sqrt{\hat{d}_j
        \hat{d}_i}} \mathbf{x}_j

    with :math:`\hat{d}_i = 1 + \sum_{j \in \mathcal{N}(i)} e_{j,i}`, where
    :math:`e_{j,i}` denotes the edge weight from source node :obj:`j` to target
    node :obj:`i` (default: :obj:`1.0`)

    Args:
        in_channels (int): Size of each input sample, or :obj:`-1` to derive
            the size from the first input(s) to the forward method.
        out_channels (int): Size of each output sample.
        improved (bool, optional): If set to :obj:`True`, the layer computes
            :math:`\mathbf{\hat{A}}` as :math:`\mathbf{A} + 2\mathbf{I}`.
            (default: :obj:`False`)
        cached (bool, optional): If set to :obj:`True`, the layer will cache
            the computation of :math:`\mathbf{\hat{D}}^{-1/2} \mathbf{\hat{A}}
            \mathbf{\hat{D}}^{-1/2}` on first execution, and will use the
            cached version for further executions.
            This parameter should only be set to :obj:`True` in transductive
            learning scenarios. (default: :obj:`False`)
        add_self_loops (bool, optional): If set to :obj:`False`, will not add
            self-loops to the input graph. By default, self-loops will be added
            in case :obj:`normalize` is set to :obj:`True`, and not added
            otherwise. (default: :obj:`None`)
        normalize (bool, optional): Whether to add self-loops and compute
            symmetric normalization coefficients on-the-fly.
            (default: :obj:`True`)
        bias (bool, optional): If set to :obj:`False`, the layer will not learn
            an additive bias. (default: :obj:`True`)
        **kwargs (optional): Additional arguments of
            :class:`torch_geometric.nn.conv.MessagePassing`.

    Shapes:
        - **input:**
          node features :math:`(|\mathcal{V}|, F_{in})`,
          edge indices :math:`(2, |\mathcal{E}|)`
          or sparse matrix :math:`(|\mathcal{V}|, |\mathcal{V}|)`,
          edge weights :math:`(|\mathcal{E}|)` *(optional)*
        - **output:** node features :math:`(|\mathcal{V}|, F_{out})`
    """
    # 타입 힌트
    _cached_edge_index: Optional[OptPairTensor]
    _cached_adj_t: Optional[SparseTensor]

    def __init__(
        self,
        in_channels: int, # 입력 차원
        out_channels: int, # 출력 차원
        improved: bool = False, 
        cached: bool = False, # 정규화된 adjacency를 캐시할지
        add_self_loops: Optional[bool] = None, # None이면 normalize 값에 따라 자동 결정
        normalize: bool = True, # normalization 여부
        bias: bool = True, # bias 텀 여부
        **kwargs,
    ):
        # 기본 message aggregation을 'add'로 설정함. 
        kwargs.setdefault('aggr', 'add')
        super().__init__(**kwargs)

        # 명시적으로 add_self_loops를 넘기지 않으면 normalize값을 따른다(정규화할 때는 self-loop가 필요하니 True가 기본)
        if add_self_loops is None:
            add_self_loops = normalize
        # self-loop을 추가하는데 정규화를 끈 상태는 논리적으로 지원하지 않으므로 예외
        if add_self_loops and not normalize:
            raise ValueError(f"'{self.__class__.__name__}' does not support "
                             f"adding self-loops to the graph when no "
                             f"on-the-fly normalization is applied")

        # 인자들을 변수로 저장
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.improved = improved
        self.cached = cached
        self.add_self_loops = add_self_loops
        self.normalize = normalize
        self._cached_edge_index = None
        self._cached_adj_t = None

        # 내부 선형 변환 함수: 입력 features에 대해 weight를 곱함. 
        # weight 초기화: Glorot(Xavier) 사용
        self.lin = Linear(in_channels, out_channels, bias=False,
                          weight_initializer='glorot')

        if bias: # bias 사용 시 learnable Parameter로 생성
            self.bias = Parameter(torch.empty(out_channels))
        else: # 사용 안 하는 경우 파라미터로 등록하지 않음
            self.register_parameter('bias', None)

        # 파라미터 초기화 (아래 reset_parameters 함수)
        self.reset_parameters()

    def reset_parameters(self):
        super().reset_parameters() # 부모 클래스의 초기화 코드를 먼저 실행
        self.lin.reset_parameters() # self.lin 가중치 초기화
        zeros(self.bias) # bais는 0으로 초기화
        self._cached_edge_index = None
        self._cached_adj_t = None



    def forward(self, x: Tensor, edge_index: Adj,
                edge_weight: OptTensor = None) -> Tensor:
                # x         : 노드 feature 행렬 (|V|, F_in)
                # edge_index: adjacency (tensor 또는 SparseTensor)
                # edge_weight: 엣지 가중치

        # bipartite message passing을 지원하지 않음. 즉 (x_source, x_target)와 같은 튜플을 입력받으면 에러를 발생
        if isinstance(x, (tuple, list)):
            raise ValueError(f"'{self.__class__.__name__}' received a tuple "
                             f"of node features as input while this layer "
                             f"does not support bipartite message passing. "
                             f"Please try other layers such as 'SAGEConv' or "
                             f"'GraphConv' instead")

        ### 1. normalize가 True이면 정규화를 수행 ###
        if self.normalize:
            # Tensor일 경우
            if isinstance(edge_index, Tensor):
                # 캐시에 저장된 값 사용
                cache = self._cached_edge_index
                # 캐시에 저장된 값이 없다면:
                if cache is None:
                    # 앞에서 정의한 gcn_norm 함수로 (edge_index, edge_weight) 정규화 수행
                    edge_index, edge_weight = gcn_norm(  # yapf: disable
                        edge_index, edge_weight, x.size(self.node_dim),
                        self.improved, self.add_self_loops, self.flow, x.dtype)
                    # cached==True이면 캐시에 저장
                    if self.cached:
                        self._cached_edge_index = (edge_index, edge_weight)
                else:
                    edge_index, edge_weight = cache[0], cache[1]

            # SparseTensor일 경우에도 동일하게 정규화 실행
            elif isinstance(edge_index, SparseTensor):
                cache = self._cached_adj_t
                if cache is None:
                    edge_index = gcn_norm(  # yapf: disable
                        edge_index, edge_weight, x.size(self.node_dim),
                        self.improved, self.add_self_loops, self.flow, x.dtype)
                    if self.cached:
                        self._cached_adj_t = edge_index
                else:
                    edge_index = cache



        #### 2. 노드 feature 선형 변환 ###
        x = self.lin(x)

        ### 3. MessagePassing의 propagate 호출 ####
        # propagate 함수에서 message, aggregate, update 과정을 수행함.
        out = self.propagate(edge_index, x=x, edge_weight=edge_weight)


        ### 4. bias가 있으면 더해줌 ###
        if self.bias is not None:
            out = out + self.bias

        # 최종 output 반환: (|V|, out_channels)
        return out



    # propagate가 각 edge에 대해 호출하는 message 함수
    # edge 가중치가 없으면 그대로 x_j를 반환하고,
    # edge 가중치가 있다면 각 x_j(message)에 scalar weight을 곱해서 반환한다.
    def message(self, x_j: Tensor, edge_weight: OptTensor) -> Tensor:
        return x_j if edge_weight is None else edge_weight.view(-1, 1) * x_j


    # MessagePassing 클래스에서 message_and_aggregate 콜백을 통해 두 단계를 한 번에 처리하기 위한 코드
    # adj_t(정규화된 adjacency)와 x를 받아 spmm(sparse matrix × dense matrix)로 한 번에 계산하여 aggregation 수행
    # 이때 aggr으로는 ['sum', 'mean', 'min', 'max']가 들어갈 수 있음
    def message_and_aggregate(self, adj_t: Adj, x: Tensor) -> Tensor:
        return spmm(adj_t, x, reduce=self.aggr)