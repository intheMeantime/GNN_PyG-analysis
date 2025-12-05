import typing
from typing import Optional, Tuple, Union

# PyTorch 관련 모듈
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Parameter

from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.dense.linear import Linear
from torch_geometric.nn.inits import glorot, zeros
from torch_geometric.typing import ( # PyG의 type들
    Adj,
    NoneType,
    OptPairTensor,
    OptTensor,
    Size,
    SparseTensor,
    torch_sparse,
)
from torch_geometric.utils import (
    add_self_loops,
    is_torch_sparse_tensor,
    remove_self_loops,
    softmax,
)
from torch_geometric.utils.sparse import set_sparse_value

if typing.TYPE_CHECKING:
    from typing import overload
else:
    from torch.jit import _overload_method as overload


class GATConv(MessagePassing):
    r"""The graph attentional operator from the `"Graph Attention Networks"
    <https://arxiv.org/abs/1710.10903>`_ paper.

    .. math::
        \mathbf{x}^{\prime}_i = \sum_{j \in \mathcal{N}(i) \cup \{ i \}}
        \alpha_{i,j}\mathbf{\Theta}_t\mathbf{x}_{j},

    where the attention coefficients :math:`\alpha_{i,j}` are computed as

    .. math::
        \alpha_{i,j} =
        \frac{
        \exp\left(\mathrm{LeakyReLU}\left(
        \mathbf{a}^{\top}_{s} \mathbf{\Theta}_{s}\mathbf{x}_i
        + \mathbf{a}^{\top}_{t} \mathbf{\Theta}_{t}\mathbf{x}_j
        \right)\right)}
        {\sum_{k \in \mathcal{N}(i) \cup \{ i \}}
        \exp\left(\mathrm{LeakyReLU}\left(
        \mathbf{a}^{\top}_{s} \mathbf{\Theta}_{s}\mathbf{x}_i
        + \mathbf{a}^{\top}_{t}\mathbf{\Theta}_{t}\mathbf{x}_k
        \right)\right)}.

    If the graph has multi-dimensional edge features :math:`\mathbf{e}_{i,j}`,
    the attention coefficients :math:`\alpha_{i,j}` are computed as

    .. math::
        \alpha_{i,j} =
        \frac{
        \exp\left(\mathrm{LeakyReLU}\left(
        \mathbf{a}^{\top}_{s} \mathbf{\Theta}_{s}\mathbf{x}_i
        + \mathbf{a}^{\top}_{t} \mathbf{\Theta}_{t}\mathbf{x}_j
        + \mathbf{a}^{\top}_{e} \mathbf{\Theta}_{e} \mathbf{e}_{i,j}
        \right)\right)}
        {\sum_{k \in \mathcal{N}(i) \cup \{ i \}}
        \exp\left(\mathrm{LeakyReLU}\left(
        \mathbf{a}^{\top}_{s} \mathbf{\Theta}_{s}\mathbf{x}_i
        + \mathbf{a}^{\top}_{t} \mathbf{\Theta}_{t}\mathbf{x}_k
        + \mathbf{a}^{\top}_{e} \mathbf{\Theta}_{e} \mathbf{e}_{i,k}
        \right)\right)}.

    If the graph is not bipartite, :math:`\mathbf{\Theta}_{s} =
    \mathbf{\Theta}_{t}`.

    Args:
        in_channels (int or tuple): Size of each input sample, or :obj:`-1` to
            derive the size from the first input(s) to the forward method.
            A tuple corresponds to the sizes of source and target
            dimensionalities in case of a bipartite graph.
        out_channels (int): Size of each output sample.
        heads (int, optional): Number of multi-head-attentions.
            (default: :obj:`1`)
        concat (bool, optional): If set to :obj:`False`, the multi-head
            attentions are averaged instead of concatenated.
            (default: :obj:`True`)
        negative_slope (float, optional): LeakyReLU angle of the negative
            slope. (default: :obj:`0.2`)
        dropout (float, optional): Dropout probability of the normalized
            attention coefficients which exposes each node to a stochastically
            sampled neighborhood during training. (default: :obj:`0`)
        add_self_loops (bool, optional): If set to :obj:`False`, will not add
            self-loops to the input graph. (default: :obj:`True`)
        edge_dim (int, optional): Edge feature dimensionality (in case
            there are any). (default: :obj:`None`)
        fill_value (float or torch.Tensor or str, optional): The way to
            generate edge features of self-loops (in case
            :obj:`edge_dim != None`).
            If given as :obj:`float` or :class:`torch.Tensor`, edge features of
            self-loops will be directly given by :obj:`fill_value`.
            If given as :obj:`str`, edge features of self-loops are computed by
            aggregating all features of edges that point to the specific node,
            according to a reduce operation. (:obj:`"add"`, :obj:`"mean"`,
            :obj:`"min"`, :obj:`"max"`, :obj:`"mul"`). (default: :obj:`"mean"`)
        bias (bool, optional): If set to :obj:`False`, the layer will not learn
            an additive bias. (default: :obj:`True`)
        residual (bool, optional): If set to :obj:`True`, the layer will add
            a learnable skip-connection. (default: :obj:`False`)
        **kwargs (optional): Additional arguments of
            :class:`torch_geometric.nn.conv.MessagePassing`.

    Shapes:
        - **input:**
          node features :math:`(|\mathcal{V}|, F_{in})` or
          :math:`((|\mathcal{V_s}|, F_{s}), (|\mathcal{V_t}|, F_{t}))`
          if bipartite,
          edge indices :math:`(2, |\mathcal{E}|)`,
          edge features :math:`(|\mathcal{E}|, D)` *(optional)*
        - **output:** node features :math:`(|\mathcal{V}|, H * F_{out})` or
          :math:`((|\mathcal{V}_t|, H * F_{out})` if bipartite.
          If :obj:`return_attention_weights=True`, then
          :math:`((|\mathcal{V}|, H * F_{out}),
          ((2, |\mathcal{E}|), (|\mathcal{E}|, H)))`
          or :math:`((|\mathcal{V_t}|, H * F_{out}), ((2, |\mathcal{E}|),
          (|\mathcal{E}|, H)))` if bipartite
    """
    
    def __init__(
        self,
        in_channels: Union[int, Tuple[int, int]], # 입력 feature 차원. 정수 한 개이거나, bipartite일 경우 (in_src, in_dst) 튜플
        out_channels: int, # 헤드당 출력 차원
        heads: int = 1, # multi-head attention 개수
        concat: bool = True,  #multi-head의 출력을 concat(True)할지 mean(False)할지.
        negative_slope: float = 0.2, # LeakyReLU의 기울기(α)
        dropout: float = 0.0, #  attention 확률 드롭아웃
        add_self_loops: bool = True, # self-loop 자동 추가 여부
        edge_dim: Optional[int] = None, # 엣지 특성 차원 (없으면 None)
        fill_value: Union[float, Tensor, str] = 'mean', # self-loop 엣지 특성 생성 방법 (숫자 or 텐서 or aggreate 방식)
        bias: bool = True, # bias 텀 여부
        residual: bool = False, # residual connection 여부
        **kwargs,
    ):

        # 기본 message aggregation을 'add'로 설정함. 
        kwargs.setdefault('aggr', 'add')
        # 부모 클래스 초기화
        super().__init__(node_dim=0, **kwargs)

        # 인자들을 변수로 저장
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat = concat
        self.negative_slope = negative_slope
        self.dropout = dropout
        self.add_self_loops = add_self_loops
        self.edge_dim = edge_dim
        self.fill_value = fill_value
        self.residual = residual


        # In case we are operating in bipartite graphs, we apply separate
        # transformations 'lin_src' and 'lin_dst' to source and target nodes:
        ### 리니어 레이어 변수 정의 ###
        self.lin = self.lin_src = self.lin_dst = None

        # 인풋 차원이 정수인 경우 (bipartite 그래프가 아닌 경우)
        if isinstance(in_channels, int):
            # 하나의 linear layer(lin)으로 모든 노드 특징을 (heads*out_channals) 차원으로 변환
            self.lin = Linear(in_channels, heads * out_channels, bias=False,
                              weight_initializer='glorot')
        # biparitite 타입 그래프인 경우
        else:
            # source 노드에는 lin_src 리니어 레이어로 차원 변환
            self.lin_src = Linear(in_channels[0], heads * out_channels, False,
                                  weight_initializer='glorot')
            # target(destination) 노드에는 lin_dst 리니어 레이어로 차원 변환
            self.lin_dst = Linear(in_channels[1], heads * out_channels, False,
                                  weight_initializer='glorot')


        # The learnable parameters to compute attention coefficients:
        # attention 계산에서 각각 source(i)와 target(j)에 곱해지는 벡터
        self.att_src = Parameter(torch.empty(1, heads, out_channels))
        self.att_dst = Parameter(torch.empty(1, heads, out_channels))


        ### EDGE 관련 ###
        # 엣지 feature가 있으면,
        if edge_dim is not None:
            # linear layer(lin_edge)로 엣지 feature를 선형 변환
            self.lin_edge = Linear(edge_dim, heads * out_channels, bias=False,
                                   weight_initializer='glorot')
            # attention 계산에도 포함
            self.att_edge = Parameter(torch.empty(1, heads, out_channels))
        else: # 엣지 feature가 없으면 None으로 둠
            self.lin_edge = None
            self.register_parameter('att_edge', None)

        # The number of output channels
        # concat 여부(t/f)에 따라 실제 출력 차원 결정
        total_out_channels = out_channels * (heads if concat else 1)

        # residual connection을 넣는다면, 
        if residual:
            # 선형 레이어 self.res 정의 total_out_channels로 매핑(bipartite이면 대상 노드(in_channels[1]) 차원 사용)
            self.res = Linear(
                in_channels
                if isinstance(in_channels, int) else in_channels[1],
                total_out_channels,
                bias=False,
                weight_initializer='glorot',
            )
        else: # 적용 안 하는 경우 None으로 둠
            self.register_parameter('res', None)

        # bias term을 둔다면, 파라미터 등록
        if bias:
            self.bias = Parameter(torch.empty(total_out_channels))
        else: # 안 쓰면 None으로 둠
            self.register_parameter('bias', None)

        # 밑에서 정의한 함수로 모든 파라미터들 초기화
        self.reset_parameters()


    # 파라미터 초기화 하는 함수
    def reset_parameters(self):
        super().reset_parameters()
        if self.lin is not None:
            self.lin.reset_parameters()
        if self.lin_src is not None:
            self.lin_src.reset_parameters()
        if self.lin_dst is not None:
            self.lin_dst.reset_parameters()
        if self.lin_edge is not None:
            self.lin_edge.reset_parameters()
        if self.res is not None:
            self.res.reset_parameters()
        glorot(self.att_src)
        glorot(self.att_dst)
        glorot(self.att_edge)
        zeros(self.bias)



    @overload
    def forward(
        self,
        x: Union[Tensor, OptPairTensor],
        edge_index: Adj,
        edge_attr: OptTensor = None,
        size: Size = None,
        return_attention_weights: NoneType = None,
    ) -> Tensor:
        pass

    @overload
    def forward(  # noqa: F811
        self,
        x: Union[Tensor, OptPairTensor],
        edge_index: Tensor,
        edge_attr: OptTensor = None,
        size: Size = None,
        return_attention_weights: bool = None,
    ) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        pass

    @overload
    def forward(  # noqa: F811
        self,
        x: Union[Tensor, OptPairTensor],
        edge_index: SparseTensor,
        edge_attr: OptTensor = None,
        size: Size = None,
        return_attention_weights: bool = None,
    ) -> Tuple[Tensor, SparseTensor]:
        pass



    def forward(  # noqa: F811
        self,
        x: Union[Tensor, OptPairTensor], # 노드 feature. 텐서 (N, F) or bipartite인 경우 튜플 (x_src, x_dst)
        edge_index: Adj, # 엣지 정보 Adjacency matrix
        edge_attr: OptTensor = None, # 엣지 feature
        size: Size = None, # bipartite 연산 시 사용되는 adjacency 모양 사이즈 
        return_attention_weights: Optional[bool] = None, # attention 가중치를 같이 반환할지 여부
    ) -> Union[
            Tensor,
            Tuple[Tensor, Tuple[Tensor, Tensor]],
            Tuple[Tensor, SparseTensor],
    ]:
        r"""Runs the forward pass of the module.

        Args:
            x (torch.Tensor or (torch.Tensor, torch.Tensor)): The input node
                features.
            edge_index (torch.Tensor or SparseTensor): The edge indices.
            edge_attr (torch.Tensor, optional): The edge features.
                (default: :obj:`None`)
            size ((int, int), optional): The shape of the adjacency matrix.
                (default: :obj:`None`)
            return_attention_weights (bool, optional): If set to :obj:`True`,
                will additionally return the tuple
                :obj:`(edge_index, attention_weights)`, holding the computed
                attention weights for each edge. (default: :obj:`None`)
        """
        # NOTE: attention weights will be returned whenever
        # `return_attention_weights` is set to a value, regardless of its
        # actual value (might be `True` or `False`). This is a current somewhat
        # hacky workaround to allow for TorchScript support via the
        # `torch.jit._overload` decorator, as we can only change the output
        # arguments conditioned on type (`None` or `bool`), not based on its
        # actual value.

        # 헤드 수, 헤드당 출력 차원 변수 지정 
        H, C = self.heads, self.out_channels

        # res: residual output을 저장할 변수
        res: Optional[Tensor] = None

        ### 1. 입력 특징 선형 변환 ###
        # We first transform the input node features. If a tuple is passed, we
        # transform source and target node features via separate weights:
        # 인풋 feature가 tensor일 경우 (non-bipartite)
        if isinstance(x, Tensor):
            assert x.dim() == 2, "Static graphs not supported in 'GATConv'"

            # 입력 노드 피처를 res로 선형변형해두기
            if self.res is not None:
                res = self.res(x)

            # 입력 노드 피처를 linear layer(self.lin)으로 선형 변환
            if self.lin is not None:
                x_src = x_dst = self.lin(x).view(-1, H, C) # (N, heads, out_channels)
            # 만약 self.lin이 없으면 bipartite로 간주하고,, src, dst 각각 선형 변환
            else: 
                assert self.lin_src is not None and self.lin_dst is not None
                x_src = self.lin_src(x).view(-1, H, C)
                x_dst = self.lin_dst(x).view(-1, H, C)

        # x가 (x_src, x_dst)인 경우(바이파트 그래프)
        else: 
            x_src, x_dst = x
            assert x_src.dim() == 2, "Static graphs not supported in 'GATConv'"

            # res는 x_dst에 대해서만 적용 (출력 크기 맞추기 위해)
            if x_dst is not None and self.res is not None:
                res = self.res(x_dst)

            # lin이 있는 경우, x_src와 x_dst를 lin으로 선형 변환
            if self.lin is not None:
                # If the module is initialized as non-bipartite, we expect that
                # source and destination node features have the same shape and
                # that they their transformations are shared:
                x_src = self.lin(x_src).view(-1, H, C)
                if x_dst is not None:
                    x_dst = self.lin(x_dst).view(-1, H, C)
            # bipartite일 경우 src, dst 각각 linear layer로 선형 변환
            else:
                assert self.lin_src is not None and self.lin_dst is not None
                x_src = self.lin_src(x_src).view(-1, H, C)
                if x_dst is not None:
                    x_dst = self.lin_dst(x_dst).view(-1, H, C)



        # x를 튜플 형태로 통일 (messagepassing이 튜플 형태로 받기 때문에 맞춰준다)
        x = (x_src, x_dst)


        ### 2. 노드level attention 점수 계산 ###
        # 각 노드(헤드별)마다 attention에 기여할 스칼라 값 계산
        # 마지막 차원에 스칼라값이 합쳐져 각 헤드별로 스칼라값이 생김. (shape: (N_src, H))
        alpha_src = (x_src * self.att_src).sum(dim=-1)
        # x_dst가 있는 경우는 x_dst에 대한 attention 값(alpha_dst)까지 계산.
        alpha_dst = None if x_dst is None else (x_dst * self.att_dst).sum(-1)
        # alpha는 node-level 컴포넌트 쌍 (alpha_src, alpha_dst)으로 보관
        alpha = (alpha_src, alpha_dst)


        ### 3. self loop ###
        if self.add_self_loops:
            # edge_index가 dense index tensor인 경우
            if isinstance(edge_index, Tensor):
                # We only want to add self-loops for nodes that appear both as
                # source and target nodes:
                num_nodes = x_src.size(0)
                # x_dst가 있는 경우, src와 dst중 더 적은 노드의 개수로 지정.
                if x_dst is not None:
                    num_nodes = min(num_nodes, x_dst.size(0))
                # 노드의 개수 지정
                num_nodes = min(size) if size is not None else num_nodes

                # 기존의 self_loops는 지우고, (중복 방지)
                edge_index, edge_attr = remove_self_loops(
                    edge_index, edge_attr)
                # 새로운 self_loops로 채움
                # fill_value는 self-loop 엣지의 edge_attr를 어떻게 채울지 지정 (숫자, 텐서, 또는 aggregate 방법 등)
                edge_index, edge_attr = add_self_loops(
                    edge_index, edge_attr, fill_value=self.fill_value,
                    num_nodes=num_nodes)
            # edge_index가 SparseTensor인 경우
            elif isinstance(edge_index, SparseTensor):
                # edge_dim이 없으면 
                if self.edge_dim is None:
                    # set_diag로 대각성분 설정
                    edge_index = torch_sparse.set_diag(edge_index)
                else: # sparsetensor + edge_dim이 있는 경우는 미지원
                    raise NotImplementedError(
                        "The usage of 'edge_attr' and 'add_self_loops' "
                        "simultaneously is currently not yet supported for "
                        "'edge_index' in a 'SparseTensor' form")


        ### 4. 엣지별 Attention 계산 ###
        # 엣지 단위의 최종 attention weight를 반환
        # edge_updater_type: (alpha: OptPairTensor, edge_attr: OptTensor)
        alpha = self.edge_updater(edge_index, alpha=alpha, edge_attr=edge_attr,
                                  size=size)


        ### 5. MessagePassing의 propagate 호출 ####
        # propagate 함수에서 message, aggregate, update 과정을 수행함.
        # propagate_type: (x: OptPairTensor, alpha: Tensor)
        out = self.propagate(edge_index, x=x, alpha=alpha, size=size)


        # Attention head 출력을 합칠지
        if self.concat:
            # (N, H, C) -> (N, H*C)
            out = out.view(-1, self.heads * self.out_channels)
        else:
            # 합치지 않으면 평균낸다
            # (N, H, C) -> (N, C)
            out = out.mean(dim=1)

        # residual이 존재하면 더하기
        if res is not None:
            out = out + res

        # bias가 존재하면 더하기
        if self.bias is not None:
            out = out + self.bias


        ### attention weight를 반환하는 경우 ###
        if isinstance(return_attention_weights, bool):
            if isinstance(edge_index, Tensor):
                # torchdml sparse한 텐서일 경우
                if is_torch_sparse_tensor(edge_index):
                    # TODO TorchScript requires to return a tuple
                    # 반환 torch 레이아웃를 변경하는 함수를 거쳐 반환
                    adj = set_sparse_value(edge_index, alpha)
                    return out, (adj, alpha)
                else:
                    return out, (edge_index, alpha)
            # sparseTensr 타입일 경우,
            elif isinstance(edge_index, SparseTensor):
                return out, edge_index.set_value(alpha, layout='coo')
        # 아니라면 결과만 반환
        else:
            return out





    def edge_update(self, alpha_j: Tensor, alpha_i: OptTensor,
                    edge_attr: OptTensor, index: Tensor, ptr: OptTensor,
                    dim_size: Optional[int]) -> Tensor:
        # Given edge-level attention coefficients for source and target nodes,
        # we simply need to sum them up to "emulate" concatenation:
        # 논문에서는 source와 target의 attention 값을 concat 후 W로 변환하지만
        # 코드에서는 concat 대신 합(sum)으로 동일 효과를 구현한다.
        alpha = alpha_j if alpha_i is None else alpha_j + alpha_i

        # edge가 하나도 없으면 추가 계산 없이 alpha를 바로 반환
        if index.numel() == 0:
            return alpha

        # edge feature가 있고, edge weight를 학습하는 lin_edge가 존재하는 경우
        if edge_attr is not None and self.lin_edge is not None:
            # edge_attr가 1D라면 (E,) → (E, 1) 로 reshape
            if edge_attr.dim() == 1:
                edge_attr = edge_attr.view(-1, 1)
            # edge feature를 선형 변환
            edge_attr = self.lin_edge(edge_attr)
            # edge feature를 (E, heads, out_channels) 형태로 재배열
            edge_attr = edge_attr.view(-1, self.heads, self.out_channels)
            # edge feature에 대해 weight를 곱해 가중합(weighted sum) -> edge 별로 하나의 attention 점수를 생성
            alpha_edge = (edge_attr * self.att_edge).sum(dim=-1)
            # alpha값 업데이트
            alpha = alpha + alpha_edge

        # activation 적용
        alpha = F.leaky_relu(alpha, self.negative_slope)
        # softmax까지 해주면서 진짜 수식상의 alpha 값에 도달함.
        alpha = softmax(alpha, index, ptr, dim_size)
        # dropout으로 안정적인 학습
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        return alpha


    # propagate 내부에서 각 엣지에 대해 호출되는 message
    def message(self, x_j: Tensor, alpha: Tensor) -> Tensor:
        # 노드(헤드)별 스칼라 attention 값을을 각 노드(헤드)의 벡터에 곱해서 반환
        return alpha.unsqueeze(-1) * x_j

    # 객체를 출력할 때 보기 좋게 문자열을 반환하도록 만든 포맷
    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}({self.in_channels}, '
                f'{self.out_channels}, heads={self.heads})')