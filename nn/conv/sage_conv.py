from typing import List, Optional, Tuple, Union

import torch.nn.functional as F
from torch import Tensor

from torch_geometric.nn.aggr import Aggregation, MultiAggregation
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.dense.linear import Linear
from torch_geometric.typing import Adj, OptPairTensor, Size, SparseTensor
from torch_geometric.utils import spmm


class SAGEConv(MessagePassing):
    r"""The GraphSAGE operator from the `"Inductive Representation Learning on
    Large Graphs" <https://arxiv.org/abs/1706.02216>`_ paper.

    .. math::
        \mathbf{x}^{\prime}_i = \mathbf{W}_1 \mathbf{x}_i + \mathbf{W}_2 \cdot
        \mathrm{mean}_{j \in \mathcal{N(i)}} \mathbf{x}_j

    If :obj:`project = True`, then :math:`\mathbf{x}_j` will first get
    projected via

    .. math::
        \mathbf{x}_j \leftarrow \sigma ( \mathbf{W}_3 \mathbf{x}_j +
        \mathbf{b})

    as described in Eq. (3) of the paper.

    Args:
        in_channels (int or tuple): Size of each input sample, or :obj:`-1` to
            derive the size from the first input(s) to the forward method.
            A tuple corresponds to the sizes of source and target
            dimensionalities.
        out_channels (int): Size of each output sample.
        aggr (str or Aggregation, optional): The aggregation scheme to use.
            Any aggregation of :obj:`torch_geometric.nn.aggr` can be used,
            *e.g.*, :obj:`"mean"`, :obj:`"max"`, or :obj:`"lstm"`.
            (default: :obj:`"mean"`)
        normalize (bool, optional): If set to :obj:`True`, output features
            will be :math:`\ell_2`-normalized, *i.e.*,
            :math:`\frac{\mathbf{x}^{\prime}_i}
            {\| \mathbf{x}^{\prime}_i \|_2}`.
            (default: :obj:`False`)
        root_weight (bool, optional): If set to :obj:`False`, the layer will
            not add transformed root node features to the output.
            (default: :obj:`True`)
        project (bool, optional): If set to :obj:`True`, the layer will apply a
            linear transformation followed by an activation function before
            aggregation (as described in Eq. (3) of the paper).
            (default: :obj:`False`)
        bias (bool, optional): If set to :obj:`False`, the layer will not learn
            an additive bias. (default: :obj:`True`)
        **kwargs (optional): Additional arguments of
            :class:`torch_geometric.nn.conv.MessagePassing`.

    Shapes:
        - **inputs:**
          node features :math:`(|\mathcal{V}|, F_{in})` or
          :math:`((|\mathcal{V_s}|, F_{s}), (|\mathcal{V_t}|, F_{t}))`
          if bipartite,
          edge indices :math:`(2, |\mathcal{E}|)`
        - **outputs:** node features :math:`(|\mathcal{V}|, F_{out})` or
          :math:`(|\mathcal{V_t}|, F_{out})` if bipartite
    """
    def __init__(
        self,
        in_channels: Union[int, Tuple[int, int]], # 입력 feature 차원. 정수 한 개이거나, bipartite일 경우 (in_src, in_dst) 튜플
        out_channels: int,
        aggr: Optional[Union[str, List[str], Aggregation]] = "mean",
        normalize: bool = False, # 출력 벡터를 L2 정규화할지 여부
        root_weight: bool = True, # 루트(자기자신) 노드의 feature를 결과에 더할지 여부
        project: bool = False, # 이웃 노드를 집계하기 전에 projection(선형+활성화)을 적용할지 여부
        bias: bool = True, # bias term 여부
        **kwargs,
    ):
        # 인자들을 변수로 저장
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.normalize = normalize
        self.root_weight = root_weight
        self.project = project

        # 인풋 채널이 정수면, 튜플(x,x)로 바꿔주기 (코드 편의성을 위해)
        if isinstance(in_channels, int):
            in_channels = (in_channels, in_channels)

        # aggreate 방식이 'lstm'이면 내부 LSTM을 위한 추가 인자(aggr_kwargs)를 kwargs에 채워 넣음
        # (LSTM aggregate의 입출력 차원으로 in_channels[0]를 사용하도록)
        if aggr == 'lstm':
            kwargs.setdefault('aggr_kwargs', {})
            kwargs['aggr_kwargs'].setdefault('in_channels', in_channels[0])
            kwargs['aggr_kwargs'].setdefault('out_channels', in_channels[0])

        # 부모 클래스 초기화
        # (MessagePassing의 생성자를 호출. aggr 방식과 kwargs를 전달.)
        super().__init__(aggr, **kwargs)


        ### project를 위한 linear layer(lin) 생성 ###
        # project=True이면 (이웃 노드 먼저 변환)
        if self.project:
            if in_channels[0] <= 0:
                raise ValueError(f"'{self.__class__.__name__}' does not "
                                 f"support lazy initialization with "
                                 f"`project=True`")
            # 이웃 노드 feature를 먼저 선형변환하도록 하는 Linear weight matrix(torch.empty)를 생성
            self.lin = Linear(in_channels[0], in_channels[0], bias=True)


        # 집계 모듈이 MultiAggregation인 경우 출력 차원 계산
        if isinstance(self.aggr_module, MultiAggregation):
            # MultiAggregation를 사용할 경우, 실제로 집계 결과가 어떤 차원으로 나오는지(get_out_channels)를 확인 후 aggr_out_channels에 저장
            aggr_out_channels = self.aggr_module.get_out_channels(
                in_channels[0])
        else:
            # 아니면 input 채널과 동일하게 지정
            aggr_out_channels = in_channels[0]


        #### aggregate 이후에 적용할 linear layer (lin_l) 생성 ###
        self.lin_l = Linear(aggr_out_channels, out_channels, bias=bias)

        # root_weight=True이면, 자기 자신 feature를 변환해서 결과에 더할 (lin_r)까지 생성
        if self.root_weight:
            self.lin_r = Linear(in_channels[1], out_channels, bias=False)

        # 밑에서 정의하는 함수로 파라미터 초기화
        self.reset_parameters()


    # linear layer 파라미터 초기화 (lin, lin_l, lin_r)
    def reset_parameters(self):
        super().reset_parameters()
        if self.project:
            self.lin.reset_parameters()
        self.lin_l.reset_parameters()
        if self.root_weight:
            self.lin_r.reset_parameters()



    def forward(
        self,
        x: Union[Tensor, OptPairTensor], # node feature. 텐서 (N, F) or bipartite인 경우 튜플 (x_src, x_dst)
        edge_index: Adj, ### 여기서 GraphSage는 Random Sampling된 이웃들로 이루어진 Adjacency matrix를 받아오게 된다. ###
        size: Size = None, # bipartite 연산 시 사용되는 adjacency 모양 사이즈 
    ) -> Tensor:


        # x가 인풋 채널이 정수면, 튜플(x,x)로 바꿔주기 (코드 편의성을 위해)
        if isinstance(x, Tensor):
            x = (x, x)

        ### 1. project=True이면!!, x[0](src)에 self.lin을 곱하고 ReLU 적용 ###
        # 이웃의 feature를 미리 projection 해서 (W₃) aggreate하도록 선택 가능 (paper Eq.3 - pooling)
        if self.project and hasattr(self, 'lin'):
            x = (self.lin(x[0]).relu(), x[1])


        ### 2. MessagePassing의 propagate 호출 ####
        # propagate 함수에서 message, aggregate, update 과정을 수행함.
        # propagate_type: (x: OptPairTensor)
        out = self.propagate(edge_index, x=x, size=size)

        ### 3. aggregate 결과(==이웃 feature의 aggregate)에 lin_l 를 곱합(변환) ###
        out = self.lin_l(out)

        # target node (root node)
        x_r = x[1]
        ### 4. root_weight=True이, lin_r(x_r)를 더해 루트노드(자기자신)의 변환된 feature를 결과에 합산. ###
        if self.root_weight and x_r is not None:
            out = out + self.lin_r(x_r)

        ### 5. 각 노드의 출력 벡터를 L2 정규화 ###
        if self.normalize:ㄴ
            out = F.normalize(out, p=2., dim=-1)

        #|V| or |V_t|, out_channels 텐서
        return out


    # propagate 내부에서 각 엣지에 대해 호출되는 message
    # graphsage에서 message는 이웃노드의 x_j 자체임.
    def message(self, x_j: Tensor) -> Tensor:
        return x_j

    # MessagePassing 클래스에서 message_and_aggregate 콜백을 통해 두 단계를 한 번에 처리하기 위한 코드
    # adj_t(정규화된 adjacency)와 x를 받아 spmm(sparse matrix × dense matrix)로 한 번에 계산하여 aggregation 수행
    # 이때 aggr으로는 ['sum', 'mean', 'min', 'max']가 들어갈 수 있음
    def message_and_aggregate(self, adj_t: Adj, x: OptPairTensor) -> Tensor:
        if isinstance(adj_t, SparseTensor):
            adj_t = adj_t.set_value(None, layout=None)
        return spmm(adj_t, x[0], reduce=self.aggr)


    # 객체를 출력할 때 보기 좋게 문자열을 반환하도록 만든 포맷
    # 예: SAGEConv((16, 16), 32, aggr=mean)
    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}({self.in_channels}, '
                f'{self.out_channels}, aggr={self.aggr})')